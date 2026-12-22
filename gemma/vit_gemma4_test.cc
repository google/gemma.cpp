#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "compression/types.h"
#include "gemma/configs.h"
#include "gemma/gemma.h"
#include "gemma/gemma_args.h"
#include "gemma/weights.h"
#include "ops/matmul.h"
#include "paligemma/image.h"
#include "util/mat.h"
#include "util/threading_context.h"
#include "hwy/base.h"

#if HWY_IS_TSAN
#include <thread>  // NOLINT
#endif

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS GEMMA_DISABLED_TARGETS
#endif  // HWY_DISABLED_TARGETS

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gemma/vit_gemma4_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace gcpp {
namespace HWY_NAMESPACE {

// Defined in gemma.cc.
void GenerateImageTokensT(const ModelConfig& config,
                          const RuntimeConfig& runtime_config, size_t seq_len,
                          const WeightsPtrs& weights, const Image& image,
                          ImageTokens& image_tokens, MatMulEnv& env,
                          TimingInfo& timing_info, VitWorkspace* workspace);

}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace gcpp {
namespace {

HWY_EXPORT(GenerateImageTokensT);

void AllocateNonZero(MatPtr& mat, uint64_t seed, ThreadingContext& ctx,
                     std::vector<MatOwner>& owners) {
  if (mat.IsEmpty()) return;
  mat.SetType(Type::kBF16);
  mat.SetScale(1.0f);
  owners.emplace_back();
  owners.back().AllocateFor(mat, ctx.allocator, MatPadding::kPacked);
  BF16* base = reinterpret_cast<BF16*>(mat.RowBytes(0));
  uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 1;
  for (size_t r = 0; r < mat.Rows(); ++r) {
    BF16* row = base + r * mat.Stride();
    for (size_t c = 0; c < mat.Stride(); ++c) {
      s ^= s >> 12;
      s ^= s << 25;
      s ^= s >> 27;
      const int32_t v = static_cast<int32_t>((s * 0x2545F4914F6CDD1DULL) >> 48);
      row[c] =
          hwy::BF16FromF32(static_cast<float>(v - 32768) * (0.05f / 32768.0f));
    }
  }
}

struct TestVitModel {
  ModelConfig config;
  std::unique_ptr<WeightsPtrs> weights;
  std::vector<MatOwner> owners;

  TestVitModel(ThreadingContext& ctx, size_t num_layers, uint64_t seed,
               size_t model_dim = 128)
      : config(Model::GEMMA4_2B, Type::kBF16, PromptWrapping::GEMMA_IT) {
    config.model_dim = model_dim;
    config.num_layers = 0;
    config.layer_configs.clear();
    config.vit_config.model_dim = model_dim;
    config.vit_config.seq_len = 36;  // Up to 4 soft tokens after 3x3 pooling.
    config.vit_config.layer_configs.resize(num_layers);
    const size_t heads = model_dim >= 128 ? 2 : 1;
    for (LayerConfig& vlc : config.vit_config.layer_configs) {
      vlc.model_dim = model_dim;
      vlc.ff_hidden_dim = model_dim * 2;
      vlc.heads = heads;
      vlc.kv_heads = heads;
      vlc.qkv_dim = model_dim / heads;
      HWY_ASSERT(vlc.qkv_dim >= 64);
    }

    weights = std::make_unique<WeightsPtrs>(config);
    AllocateNonZero(weights->vit_img_embedding_kernel, ++seed, ctx, owners);
    AllocateNonZero(weights->vit_img_pos_embedding, ++seed, ctx, owners);
    AllocateNonZero(weights->vit_img_head_kernel, ++seed, ctx, owners);
    for (size_t l = 0; l < num_layers; ++l) {
      LayerWeightsPtrs* vlayer = weights->VitLayer(l);
      AllocateNonZero(vlayer->qkv_einsum_w1, ++seed, ctx, owners);
      AllocateNonZero(vlayer->qkv_einsum_w2, ++seed, ctx, owners);
      AllocateNonZero(vlayer->attn_vec_einsum_w, ++seed, ctx, owners);
      AllocateNonZero(vlayer->gating_einsum_w1, ++seed, ctx, owners);
      AllocateNonZero(vlayer->gating_einsum_w2, ++seed, ctx, owners);
      AllocateNonZero(vlayer->linear_w, ++seed, ctx, owners);
      AllocateNonZero(vlayer->pre_attention_norm_scale, ++seed, ctx, owners);
      AllocateNonZero(vlayer->post_attention_norm_scale, ++seed, ctx, owners);
      AllocateNonZero(vlayer->pre_ffw_norm_scale, ++seed, ctx, owners);
      AllocateNonZero(vlayer->post_ffw_norm_scale, ++seed, ctx, owners);
      AllocateNonZero(vlayer->query_norm_scale, ++seed, ctx, owners);
      AllocateNonZero(vlayer->key_norm_scale, ++seed, ctx, owners);
    }
  }
};

Image MakeTestImage(int width, int height, size_t seed = 0) {
  std::vector<float> pixels(static_cast<size_t>(width) * height * 3);
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<float>((i * (seed * 6 + 1) + seed * 13) % 251);
  }
  Image image;
  image.Set(width, height, pixels.data());
  return image;
}

// Encodes `img` with a fresh MatMulEnv so MMAutoTune tile choices stay identical.
std::vector<float> EncodeFresh(ThreadingContext& ctx, const TestVitModel& model,
                               const Image& img, size_t budget, size_t capacity,
                               VitWorkspace* ws = nullptr) {
  MatMulEnv env(ctx);
  ImageTokens out("out", Extents2D(capacity, model.config.model_dim),
                  ctx.allocator, MatPadding::kOdd);
  out.AllocateAndAttachRowPtrs(env.row_ptrs);
  TimingInfo ti;
  RuntimeConfig rc;
  rc.max_image_tokens = budget;
  HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(model.config, rc, /*seq_len=*/64,
                                             *model.weights, img, out, env, ti,
                                             ws);
  std::vector<float> flat(out.Rows() * out.Cols());
  for (size_t r = 0; r < out.Rows(); ++r) {
    std::copy_n(out.Row(r), out.Cols(), flat.data() + r * out.Cols());
  }
  return flat;
}

void ExpectFiniteNonZero(const ImageTokens& tokens) {
  for (size_t r = 0; r < tokens.Rows(); ++r) {
    float norm_sq = 0.0f;
    const float* row = tokens.Row(r);
    for (size_t c = 0; c < tokens.Cols(); ++c) {
      ASSERT_TRUE(std::isfinite(row[c]));
      norm_sq += row[c] * row[c];
    }
    EXPECT_GT(norm_sq, 0.0f) << "row " << r;
  }
}

// Verifies that Gemma 4 ViT trims `image_tokens` rows to the actual number of
// pooled soft tokens rather than leaving trailing zero-padded rows.
TEST(VitGemma4Test, TrimsTrailingZeroPaddedSoftTokens) {
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestVitModel model(ctx, /*num_layers=*/1, /*seed=*/1);
  const ModelConfig& config = model.config;
  const WeightsPtrs* weights = model.weights.get();

  const size_t pool_dim = config.vit_config.pool_dim;
  const size_t max_soft_tokens =
      config.vit_config.seq_len / (pool_dim * pool_dim);
  ASSERT_EQ(max_soft_tokens, 4u);

  // Reuse one ImageTokens buffer across shrinking and growing pooled counts.
  ImageTokens image_tokens("image_tokens",
                           Extents2D(max_soft_tokens, config.model_dim),
                           ctx.allocator, MatPadding::kOdd);
  image_tokens.AllocateAndAttachRowPtrs(env.row_ptrs);

  struct Case {
    int width;
    int height;
    size_t expected_rows;
  };
  const Case kCases[] = {
      {100, 200, 2},  // 48x96 -> 1x2 pooled tokens (would be 4 without trim).
      {96, 96, 4},    // Grows back to full max_soft_tokens on same buffer.
      {200, 100, 2},  // Shrinks again to 2x1 pooled tokens.
      {1, 1, 4},      // Very small image upscaled to 96x96.
      {4096, 16, 4},  // Very wide image clamped to 192x48.
  };

  for (const Case& tc : kCases) {
    std::vector<float> pixels(static_cast<size_t>(tc.width) * tc.height * 3);
    for (size_t i = 0; i < pixels.size(); ++i) {
      pixels[i] = static_cast<float>(i % 251);
    }
    Image image;
    image.Set(tc.width, tc.height, pixels.data());

    TimingInfo timing_info;
    RuntimeConfig runtime_config;
    HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(config, runtime_config,
                                               /*seq_len=*/64, *weights, image,
                                               image_tokens, env, timing_info,
                                               /*workspace=*/nullptr);

    ASSERT_EQ(image_tokens.Rows(), tc.expected_rows)
        << tc.width << "x" << tc.height;
    EXPECT_EQ(timing_info.image_tokens,
              tc.expected_rows * pool_dim * pool_dim);
    for (size_t r = 0; r < image_tokens.Rows(); ++r) {
      double row_norm_sq = 0.0;
      const float* row = image_tokens.Row(r);
      for (size_t c = 0; c < image_tokens.Cols(); ++c) {
        ASSERT_TRUE(std::isfinite(row[c]));
        row_norm_sq += static_cast<double>(row[c]) * row[c];
      }
      EXPECT_GT(row_norm_sq, 0.0)
          << tc.width << "x" << tc.height << " row " << r;
    }
  }
}

TEST(VitGemma4Test, ElasticImageTokenBudgets) {
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestVitModel model(ctx, /*num_layers=*/2, /*seed=*/100);
  model.config.vit_config.seq_len = 2520;  // 280 default soft tokens.
  const ModelConfig& config = model.config;
  const WeightsPtrs& weights = *model.weights;
  const size_t pool_area =
      config.vit_config.pool_dim * config.vit_config.pool_dim;

  ImageTokens image_tokens("image_tokens", Extents2D(280, config.model_dim),
                           ctx.allocator, MatPadding::kOdd);
  image_tokens.AllocateAndAttachRowPtrs(env.row_ptrs);

  struct Case {
    int width;
    int height;
    size_t budget;
    size_t expected_rows;
  };
  const Case kCases[] = {
      {256, 256, 70, 64},    // 8x8 pooled grid.
      {400, 200, 70, 55},    // Non-square 11x5 pooled grid.
      {256, 256, 140, 121},  // 11x11 pooled grid.
      {256, 256, 280, 256},  // 16x16 pooled grid.
      {256, 256, 0, 256},    // Model default (280).
  };
  for (const Case& tc : kCases) {
    const Image img = MakeTestImage(tc.width, tc.height);
    TimingInfo ti;
    RuntimeConfig rc;
    rc.max_image_tokens = tc.budget;
    HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(config, rc, /*seq_len=*/64,
                                               weights, img, image_tokens, env,
                                               ti, /*workspace=*/nullptr);
    ASSERT_EQ(image_tokens.Rows(), tc.expected_rows)
        << tc.width << "x" << tc.height << " budget=" << tc.budget;
    EXPECT_EQ(ti.image_tokens, tc.expected_rows * pool_area);
    ExpectFiniteNonZero(image_tokens);
  }

  // Explicit 280 must match default (0) bit-for-bit.
  const Image sq_image = MakeTestImage(256, 256);
  EXPECT_EQ(EncodeFresh(ctx, model, sq_image, 0, 280),
            EncodeFresh(ctx, model, sq_image, 280, 280));

  // Under-allocated image_tokens and unsupported budgets must fail fast.
  ImageTokens small_tokens("small_tokens", Extents2D(70, config.model_dim),
                           ctx.allocator, MatPadding::kOdd);
  small_tokens.AllocateAndAttachRowPtrs(env.row_ptrs);
  TimingInfo ti;
  RuntimeConfig over_cap;
  over_cap.max_image_tokens = 140;
  EXPECT_DEATH(HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(
                   config, over_cap, /*seq_len=*/64, weights, sq_image,
                   small_tokens, env, ti, /*workspace=*/nullptr),
               "rows 140");

  for (size_t bad_budget : {1u, 100u, 560u}) {
    RuntimeConfig bad_rc;
    bad_rc.max_image_tokens = bad_budget;
    EXPECT_DEATH(HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(
                     config, bad_rc, /*seq_len=*/64, weights, sq_image,
                     image_tokens, env, ti, /*workspace=*/nullptr),
                 "Unsupported max_image_tokens");
  }
}

void AllocateTypedNonZero(MatPtr& mat, uint64_t seed, ThreadingContext& ctx,
                          std::vector<MatOwner>& owners) {
  if (mat.IsEmpty()) return;
  if (mat.GetType() != Type::kF32) {
    AllocateNonZero(mat, seed, ctx, owners);
    return;
  }
  mat.SetScale(1.0f);
  owners.emplace_back();
  owners.back().AllocateFor(mat, ctx.allocator, MatPadding::kPacked);
  float* base = reinterpret_cast<float*>(mat.RowBytes(0));
  uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 1;
  for (size_t r = 0; r < mat.Rows(); ++r) {
    float* row = base + r * mat.Stride();
    for (size_t c = 0; c < mat.Stride(); ++c) {
      s ^= s >> 12;
      s ^= s << 25;
      s ^= s >> 27;
      const int32_t v = static_cast<int32_t>((s * 0x2545F4914F6CDD1DULL) >> 48);
      row[c] = static_cast<float>(v - 32768) * (0.05f / 32768.0f);
    }
  }
}

std::unique_ptr<WeightsPtrs> AllocateSigLipVitWeights(
    const ModelConfig& config, uint64_t seed, ThreadingContext& ctx,
    std::vector<MatOwner>& owners) {
  auto weights = std::make_unique<WeightsPtrs>(config);
  MatPtr* const model_mats[] = {
      &weights->vit_img_embedding_kernel, &weights->vit_img_embedding_bias,
      &weights->vit_img_pos_embedding,    &weights->vit_encoder_norm_scale,
      &weights->vit_encoder_norm_bias,    &weights->vit_img_head_kernel,
      &weights->vit_img_head_bias,        &weights->mm_embed_norm,
  };
  for (MatPtr* m : model_mats) {
    AllocateTypedNonZero(*m, ++seed, ctx, owners);
  }
  for (size_t i = 0; i < config.vit_config.layer_configs.size(); ++i) {
    LayerWeightsPtrs* vl = weights->VitLayer(i);
    MatPtr* const layer_mats[] = {
        &vl->vit.layer_norm_0_scale, &vl->vit.layer_norm_0_bias,
        &vl->vit.layer_norm_1_scale, &vl->vit.layer_norm_1_bias,
        &vl->vit.qkv_einsum_w,       &vl->vit.qkv_einsum_b,
        &vl->vit.attn_out_w,         &vl->vit.attn_out_b,
        &vl->vit.linear_0_w,         &vl->vit.linear_0_b,
        &vl->vit.linear_1_w,         &vl->vit.linear_1_b,
    };
    for (MatPtr* m : layer_mats) {
      AllocateTypedNonZero(*m, ++seed, ctx, owners);
    }
  }
  return weights;
}

void ExpectVitWorkspaceReuse(ThreadingContext& ctx, const ModelConfig& config,
                             const WeightsPtrs& weights, const Image& image,
                             size_t out_rows) {
  VitWorkspace ws;
  auto run_once = [&]() {
    // Fresh MatMulEnv keeps MMAutoTune tile choices identical across calls.
    MatMulEnv env(ctx);
    ImageTokens out("out", Extents2D(out_rows, config.model_dim), ctx.allocator,
                    MatPadding::kOdd);
    out.AllocateAndAttachRowPtrs(env.row_ptrs);
    const size_t row_ptrs_before = env.row_ptrs.size();
    TimingInfo ti;
    HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(config, RuntimeConfig(),
                                               /*seq_len=*/out_rows, weights,
                                               image, out, env, ti, &ws);
    EXPECT_EQ(env.row_ptrs.size(), row_ptrs_before);
    EXPECT_EQ(out.Rows(), out_rows);
    ExpectFiniteNonZero(out);
    std::vector<float> flat(out.Rows() * out.Cols());
    for (size_t r = 0; r < out.Rows(); ++r) {
      std::copy_n(out.Row(r), out.Cols(), flat.data() + r * out.Cols());
    }
    return flat;
  };
  const std::vector<float> first = run_once();
  const VitWorkspace::State* ws_ptr = ws.state.get();
  ASSERT_NE(ws_ptr, nullptr);
  EXPECT_EQ(run_once(), first);
  EXPECT_EQ(ws.state.get(), ws_ptr);
}

// Verifies that PaliGemma ViT zero-pads trailing token tiles when `seq_len` is
// not a multiple of `2 * kNF`, and handles multi-layer heterogeneous heads
// without re-reshaping `vit_K_T` / `vit_V_T`.
TEST(VitGemma4Test, PaliGemmaTailPaddingAndMultiLayerReshape) {
  ThreadingContext ctx{ThreadingArgs()};

  ModelConfig config(Model::PALIGEMMA2_3B_224, Type::kBF16,
                     PromptWrapping::PALIGEMMA);
  config.model_dim = 128;
  config.num_layers = 0;
  config.layer_configs.clear();
  config.vit_config.model_dim = 128;
  config.vit_config.image_size = 28;
  config.vit_config.patch_width = 14;
  config.vit_config.seq_len = 4;  // 2x2 patches: partial tile on SIMD targets.
  config.vit_config.layer_configs.resize(2);
  for (size_t i = 0; i < 2; ++i) {
    LayerConfig& vlc = config.vit_config.layer_configs[i];
    vlc.model_dim = 128;
    vlc.ff_hidden_dim = 256;
    vlc.heads = (i == 0) ? 2 : 4;
    vlc.kv_heads = vlc.heads;
    vlc.qkv_dim = 64;
  }

  std::vector<MatOwner> owners;
  auto weights = AllocateSigLipVitWeights(config, /*seed=*/10, ctx, owners);
  std::vector<float> pixels(28 * 28 * 3, 0.25f);
  Image image;
  image.Set(28, 28, pixels.data());
  ExpectVitWorkspaceReuse(ctx, config, *weights, image,
                          config.vit_config.seq_len);
}

TEST(VitGemma4Test, WorkspaceReusesAndGrowsCapacity) {
  ThreadingContext ctx{ThreadingArgs()};
  TestVitModel model(ctx, /*num_layers=*/2, /*seed=*/200);
  const Image img1 = MakeTestImage(128, 128, /*seed=*/0);
  const Image img2 = MakeTestImage(128, 128, /*seed=*/1);
  const Image img_tall = MakeTestImage(100, 200);
  const Image img_wide = MakeTestImage(200, 100);

  VitWorkspace ws;
  const std::vector<float> ref_img1 = EncodeFresh(ctx, model, img1, 0, 70);
  EXPECT_EQ(EncodeFresh(ctx, model, img1, 0, 70, &ws), ref_img1);
  const VitWorkspace::State* first_ptr = ws.state.get();
  ASSERT_NE(first_ptr, nullptr);
  EXPECT_EQ(ws.state->num_patches, 36u);

  EXPECT_EQ(EncodeFresh(ctx, model, img2, 0, 70, &ws),
            EncodeFresh(ctx, model, img2, 0, 70));
  EXPECT_EQ(ws.state.get(), first_ptr);

  // Smaller patch counts and swapped aspect ratios reuse without reallocating.
  EXPECT_EQ(EncodeFresh(ctx, model, img_tall, 0, 70, &ws),
            EncodeFresh(ctx, model, img_tall, 0, 70));
  EXPECT_EQ(ws.state.get(), first_ptr);
  EXPECT_EQ(EncodeFresh(ctx, model, img_wide, 0, 70, &ws),
            EncodeFresh(ctx, model, img_wide, 0, 70));
  EXPECT_EQ(ws.state.get(), first_ptr);

  // Growing patch count reallocates and keeps high-water mark on smaller calls.
  EXPECT_EQ(EncodeFresh(ctx, model, img1, 70, 70, &ws),
            EncodeFresh(ctx, model, img1, 70, 70));
  EXPECT_EQ(ws.state->num_patches, 64u * 9u);
  const VitWorkspace::State* grown_ptr = ws.state.get();
  EXPECT_EQ(EncodeFresh(ctx, model, img1, 0, 70, &ws), ref_img1);
  EXPECT_EQ(ws.state.get(), grown_ptr);
  EXPECT_EQ(ws.state->num_patches, 64u * 9u);
}

TEST(VitGemma4Test, WorkspaceSharedEnvAndOutput) {
  ThreadingContext ctx{ThreadingArgs()};
  TestVitModel model(ctx, /*num_layers=*/2, /*seed=*/200);
  const Image img_tall = MakeTestImage(100, 200);
  const Image img_sq = MakeTestImage(128, 128, /*seed=*/0);

  VitWorkspace ws;
  MatMulEnv shared_env(ctx);
  ImageTokens shared_out("shared_out", Extents2D(70, model.config.model_dim),
                         ctx.allocator, MatPadding::kOdd);
  shared_out.AllocateAndAttachRowPtrs(shared_env.row_ptrs);
  TimingInfo shared_ti;
  HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(
      model.config, RuntimeConfig(), /*seq_len=*/64, *model.weights, img_tall,
      shared_out, shared_env, shared_ti, &ws);
  EXPECT_EQ(shared_out.Rows(), 2u);
  ExpectFiniteNonZero(shared_out);
  HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(
      model.config, RuntimeConfig(), /*seq_len=*/64, *model.weights, img_sq,
      shared_out, shared_env, shared_ti, &ws);
  EXPECT_EQ(shared_out.Rows(), 4u);
  ExpectFiniteNonZero(shared_out);
}

TEST(VitGemma4Test, WorkspaceMoveSemantics) {
  ThreadingContext ctx{ThreadingArgs()};
  TestVitModel model(ctx, /*num_layers=*/2, /*seed=*/200);
  const Image img1 = MakeTestImage(128, 128, /*seed=*/0);
  const Image img2 = MakeTestImage(128, 128, /*seed=*/1);
  const Image img_tall = MakeTestImage(100, 200);

  VitWorkspace ws;
  VitWorkspace moved_ws;
  const std::vector<float> ref_img1 = EncodeFresh(ctx, model, img1, 0, 70);
  (void)EncodeFresh(ctx, model, img1, 0, 70, &ws);
  (void)EncodeFresh(ctx, model, img_tall, 0, 70, &moved_ws);
  {
    VitWorkspace tmp = std::move(ws);
    EXPECT_EQ(ws.state, nullptr);  // NOLINT(bugprone-use-after-move)
    moved_ws = std::move(tmp);
  }
  const VitWorkspace::State* moved_ptr = moved_ws.state.get();
  VitWorkspace& self_ref = moved_ws;
  moved_ws = std::move(self_ref);
  EXPECT_EQ(moved_ws.state.get(), moved_ptr);
  EXPECT_EQ(EncodeFresh(ctx, model, img2, 0, 70, &moved_ws),
            EncodeFresh(ctx, model, img2, 0, 70));
  EXPECT_EQ(moved_ws.state.get(), moved_ptr);
  EXPECT_EQ(EncodeFresh(ctx, model, img1, 0, 70,
                        &ws),  // NOLINT(bugprone-use-after-move)
            ref_img1);
}

TEST(VitGemma4Test, WorkspaceReallocatesOnConfigOrWorkerChange) {
  ThreadingContext ctx{ThreadingArgs()};
  TestVitModel model(ctx, /*num_layers=*/2, /*seed=*/200);
  TestVitModel alt_model(ctx, /*num_layers=*/1, /*seed=*/300, /*model_dim=*/64);
  const Image img1 = MakeTestImage(128, 128, /*seed=*/0);
  const Image img2 = MakeTestImage(128, 128, /*seed=*/1);

  VitWorkspace ws;
  (void)EncodeFresh(ctx, model, img1, 0, 70, &ws);
  EXPECT_EQ(EncodeFresh(ctx, alt_model, img1, 0, 70, &ws),
            EncodeFresh(ctx, alt_model, img1, 0, 70));
  ASSERT_NE(ws.state, nullptr);
  EXPECT_EQ(ws.state->vit_config.model_dim, 64u);
  EXPECT_EQ(ws.state->activations.x.Cols(), 64u);

  ThreadingArgs ta_small;
  ta_small.max_threads = 1;
  ThreadingContext ctx_small{ta_small};
  VitWorkspace worker_ws;
  EXPECT_EQ(EncodeFresh(ctx_small, model, img1, 0, 70, &worker_ws),
            EncodeFresh(ctx, model, img1, 0, 70));
  EXPECT_EQ(EncodeFresh(ctx, model, img2, 0, 70, &worker_ws),
            EncodeFresh(ctx, model, img2, 0, 70));
  EXPECT_GE(worker_ws.state->max_workers, ctx.pools.MaxWorkers());
}

// TSan-only regression test for concurrent callers with separate workspaces.
#if HWY_IS_TSAN
TEST(VitGemma4Test, WorkspaceConcurrentCallers) {
  ThreadingContext ctx{ThreadingArgs()};
  TestVitModel model(ctx, /*num_layers=*/2, /*seed=*/200);
  const Image img1 = MakeTestImage(128, 128, /*seed=*/0);
  const Image img2 = MakeTestImage(128, 128, /*seed=*/1);
  const Image img_tall = MakeTestImage(100, 200);
  const Image img_wide = MakeTestImage(200, 100);

  ThreadingArgs ta_c;
  ta_c.max_threads = 1;
  ThreadingContext ctx_a{ta_c};
  ThreadingContext ctx_b{ta_c};
  std::vector<float> out_a, out_b;
  std::thread t_a([&] {
    VitWorkspace ws_a;
    (void)EncodeFresh(ctx_a, model, img_tall, 0, 70, &ws_a);
    out_a = EncodeFresh(ctx_a, model, img1, 0, 70, &ws_a);
  });
  std::thread t_b([&] {
    VitWorkspace ws_b;
    (void)EncodeFresh(ctx_b, model, img_wide, 0, 70, &ws_b);
    out_b = EncodeFresh(ctx_b, model, img2, 0, 70, &ws_b);
  });
  t_a.join();
  t_b.join();
  EXPECT_EQ(out_a, EncodeFresh(ctx, model, img1, 0, 70));
  EXPECT_EQ(out_b, EncodeFresh(ctx, model, img2, 0, 70));
}
#endif  // HWY_IS_TSAN

TEST(VitGemma4Test, GemmaVlmReusableWorkspace) {
  ThreadingContext ctx{ThreadingArgs()};
  ModelConfig config(Model::GEMMA3_4B, Type::kBF16, PromptWrapping::GEMMA_VLM);
  config.model_dim = 64;
  config.num_layers = 0;
  config.layer_configs.clear();
  config.vit_config.model_dim = 64;
  config.vit_config.image_size = 896;
  config.vit_config.patch_width = 14;
  config.vit_config.seq_len = 4096;  // Required by AvgPool4x4 in PrefillVit.
  config.vit_config.pool_dim = 4;
  config.vit_config.layer_configs.resize(1);
  LayerConfig& vlc = config.vit_config.layer_configs[0];
  vlc.model_dim = 64;
  vlc.ff_hidden_dim = 128;
  vlc.heads = 1;
  vlc.kv_heads = 1;
  vlc.qkv_dim = 64;

  std::vector<MatOwner> owners;
  auto weights = AllocateSigLipVitWeights(config, /*seed=*/50, ctx, owners);
  ExpectVitWorkspaceReuse(ctx, config, *weights, MakeTestImage(896, 896),
                          /*out_rows=*/256);
}
}  // namespace
}  // namespace gcpp
#endif  // HWY_ONCE
