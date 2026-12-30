// Tests that batched `ComputeEmbeddingsT` matches `ComputeEmbeddingT` of each
// prompt on a small synthetic EmbeddingGemma 2 model.

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "compression/types.h"
#include "gemma/configs.h"
#include "gemma/gemma.h"
#include "gemma/gemma_args.h"
#include "gemma/tokenizer.h"
#include "gemma/weights.h"
#include "ops/matmul.h"
#include "paligemma/image.h"
#include "tokenizer/tokenizer.h"
#include "util/mat.h"
#include "util/threading_context.h"
#include "hwy/aligned_allocator.h"
#include "hwy/base.h"

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS GEMMA_DISABLED_TARGETS
#endif  // HWY_DISABLED_TARGETS

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gemma/embeddings_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace gcpp {
namespace HWY_NAMESPACE {

// Defined in gemma.cc.
void GenerateSingleT(const PromptInput& prompt, size_t pos, size_t prefix_end,
                     const ModelConfig& config,
                     const RuntimeConfig& runtime_config,
                     const AesCtrEngine& engine, uint64_t rng_stream_base,
                     const WeightsPtrs& weights, KVCache& kv_cache,
                     MatMulEnv& env, TimingInfo& timing_info);
void GenerateBatchT(const ModelConfig& config,
                    const RuntimeConfig& runtime_config,
                    const AesCtrEngine& engine, uint64_t rng_stream_base,
                    const WeightsPtrs& weights, AllQueries& all_queries,
                    MatMulEnv& env, TimingInfo& timing_info);
void GenerateImageTokensT(const ModelConfig& config,
                          const RuntimeConfig& runtime_config, size_t seq_len,
                          const WeightsPtrs& weights, const Image& image,
                          ImageTokens& image_tokens, MatMulEnv& env,
                          TimingInfo& timing_info, VitWorkspace* workspace);
void ComputeEmbeddingT(const RuntimeConfig& runtime_config_in,
                       const PromptInput& input, const ModelConfig& config,
                       const InferenceArgs& inference,
                       const WeightsPtrs& weights,
                       hwy::AlignedVector<float>& embedding, MatMulEnv& env);
void ComputeEmbeddingsT(const RuntimeConfig& runtime_config_in,
                        hwy::Span<const PromptInput> inputs,
                        const ModelConfig& config,
                        const InferenceArgs& inference,
                        const WeightsPtrs& weights,
                        std::vector<hwy::AlignedVector<float>>& embeddings,
                        MatMulEnv& env, EmbeddingsWorkspace* workspace);

}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace gcpp {
namespace {

HWY_EXPORT(GenerateSingleT);
HWY_EXPORT(GenerateBatchT);
HWY_EXPORT(GenerateImageTokensT);
HWY_EXPORT(ComputeEmbeddingT);
HWY_EXPORT(ComputeEmbeddingsT);

bool IsUnused(const char* name) {
  for (const char* prefix : {"att_ein", "qkv_ein", "gating_ein"}) {
    if (strncmp(name, prefix, strlen(prefix)) == 0) return true;
  }
  return false;
}

void AllocateRandom(MatPtr& mat, uint64_t seed, ThreadingContext& ctx,
                    std::vector<MatOwner>& owners) {
  if (mat.IsEmpty()) return;
  mat.SetType(Type::kBF16);
  mat.SetScale(1.0f);
  owners.emplace_back();
  owners.back().AllocateFor(mat, ctx.allocator, MatPadding::kPacked);
  BF16* base = reinterpret_cast<BF16*>(mat.RowBytes(0));
  float mean = 0.0f;
  if (strncmp(mat.Name(), "skip_scale", 10) == 0) {
    mean = 0.95f;
  } else if (strncmp(mat.Name(), "query_norm", 10) == 0 ||
             strncmp(mat.Name(), "key_norm", 8) == 0) {
    mean = -0.75f;  // RMSNorm adds 1.0.
  }
  uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 1;
  for (size_t r = 0; r < mat.Rows(); ++r) {
    BF16* row = base + r * mat.Stride();
    for (size_t c = 0; c < mat.Stride(); ++c) {
      s ^= s >> 12;
      s ^= s << 25;
      s ^= s >> 27;
      const int32_t v = static_cast<int32_t>((s * 0x2545F4914F6CDD1DULL) >> 48);
      row[c] = hwy::BF16FromF32(mean + static_cast<float>(v - 32768) *
                                           (0.02f / 32768.0f));
    }
  }
}

struct TestModel {
  explicit TestModel(ThreadingContext& ctx,
                     Model model = Model::EMBEDDING_GEMMA2_LM,
                     PromptWrapping wrapping = PromptWrapping::GEMMA_IT)
      : config(model, Type::kBF16, wrapping) {
    config.num_layers = 6;  // 5 sliding-window + 1 global attention layer.
    config.model_dim = 256;
    config.ple_dim = 256;
    config.vocab_size = 512;
    config.layer_configs.resize(config.num_layers);
    config.attention_window_sizes.resize(config.num_layers);
    for (size_t i = 0; i < config.num_layers; ++i) {
      LayerConfig& lc = config.layer_configs[i];
      lc.model_dim = config.model_dim;
      lc.ple_dim = config.ple_dim;
      lc.ff_hidden_dim = 512;
      if (i + 1 < config.num_layers) config.attention_window_sizes[i] = 16;
    }
    if (model == Model::EMBEDDING_GEMMA2) {
      config.vit_config.model_dim = 128;
      config.vit_config.seq_len = 36;  // Up to 4 soft tokens after 3x3 pooling.
      config.vit_config.layer_configs.resize(2);
      for (LayerConfig& vlc : config.vit_config.layer_configs) {
        vlc.model_dim = 128;
        vlc.ff_hidden_dim = 256;
        vlc.heads = 2;
        vlc.kv_heads = 2;
        vlc.qkv_dim = 64;
      }
    }
    weights = std::make_unique<WeightsPtrs>(config);
    uint64_t seed = 1;
    AllocateRandom(weights->embedder_input_embedding, ++seed, ctx, owners);
    AllocateRandom(weights->final_norm_scale, ++seed, ctx, owners);
    AllocateRandom(weights->ple_model_proj, ++seed, ctx, owners);
    AllocateRandom(weights->ple_proj_norm, ++seed, ctx, owners);
    AllocateRandom(weights->default_proj, ++seed, ctx, owners);
    for (size_t i = 0; i < config.num_layers; ++i) {
      LayerWeightsPtrs* layer = weights->GetLayer(i);
      layer->ForEachTensor(nullptr, nullptr, [&](const TensorArgs& t) {
        if (IsUnused(t.mat.Name())) return;
        AllocateRandom(t.mat, ++seed, ctx, owners);
      });
    }
    if (model == Model::EMBEDDING_GEMMA2) {
      AllocateRandom(weights->vit_img_embedding_kernel, ++seed, ctx, owners);
      AllocateRandom(weights->vit_img_pos_embedding, ++seed, ctx, owners);
      AllocateRandom(weights->vit_img_head_kernel, ++seed, ctx, owners);
      for (size_t i = 0; i < config.vit_config.layer_configs.size(); ++i) {
        LayerWeightsPtrs* vlayer = weights->VitLayer(i);
        AllocateRandom(vlayer->qkv_einsum_w1, ++seed, ctx, owners);
        AllocateRandom(vlayer->qkv_einsum_w2, ++seed, ctx, owners);
        AllocateRandom(vlayer->attn_vec_einsum_w, ++seed, ctx, owners);
        AllocateRandom(vlayer->gating_einsum_w1, ++seed, ctx, owners);
        AllocateRandom(vlayer->gating_einsum_w2, ++seed, ctx, owners);
        AllocateRandom(vlayer->linear_w, ++seed, ctx, owners);
        AllocateRandom(vlayer->pre_attention_norm_scale, ++seed, ctx, owners);
        AllocateRandom(vlayer->post_attention_norm_scale, ++seed, ctx, owners);
        AllocateRandom(vlayer->pre_ffw_norm_scale, ++seed, ctx, owners);
        AllocateRandom(vlayer->post_ffw_norm_scale, ++seed, ctx, owners);
        AllocateRandom(vlayer->query_norm_scale, ++seed, ctx, owners);
        AllocateRandom(vlayer->key_norm_scale, ++seed, ctx, owners);
      }
    }
  }

  ModelConfig config;
  std::unique_ptr<WeightsPtrs> weights;
  std::vector<MatOwner> owners;
};

double NormSquared(hwy::Span<const float> v) {
  double sum = 0.0;
  for (float x : v) sum += static_cast<double>(x) * x;
  return sum;
}

double Cosine(hwy::Span<const float> a, hwy::Span<const float> b) {
  HWY_ASSERT(a.size() == b.size());
  double ab = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    ab += static_cast<double>(a[i]) * b[i];
  }
  const double aa = NormSquared(a);
  const double bb = NormSquared(b);
  HWY_ASSERT(aa > 0.0 && bb > 0.0);
  return ab / std::sqrt(aa * bb);
}

std::vector<std::vector<int>> MakePrompts(const std::vector<size_t>& lengths,
                                          size_t vocab_size) {
  std::vector<std::vector<int>> prompts;
  for (size_t p = 0; p < lengths.size(); ++p) {
    std::vector<int> prompt(lengths[p]);
    for (size_t i = 0; i < lengths[p]; ++i) {
      prompt[i] =
          static_cast<int>((i * 131 + p * 7919 + 7) % (vocab_size - 4)) + 2;
    }
    prompts.push_back(std::move(prompt));
  }
  return prompts;
}

void CheckBatchedMatchesSingle(const std::vector<size_t>& lengths) {
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestModel model(ctx);
  InferenceArgs inference;
  inference.seq_len = 2048;
  RuntimeConfig runtime_config;

  const std::vector<std::vector<int>> storage =
      MakePrompts(lengths, model.config.vocab_size);
  std::vector<PromptInput> inputs;
  for (const std::vector<int>& p : storage) inputs.emplace_back(p);

  // Reuses one workspace: grows from 1 prompt to all, then reuses for 2.
  EmbeddingsWorkspace workspace;
  std::vector<hwy::AlignedVector<float>> batched;
  HWY_DYNAMIC_DISPATCH(ComputeEmbeddingsT)(
      runtime_config, hwy::Span<const PromptInput>(inputs.data(), 1),
      model.config, inference, *model.weights, batched, env, &workspace);
  HWY_DYNAMIC_DISPATCH(ComputeEmbeddingsT)(
      runtime_config, hwy::Span<const PromptInput>(inputs), model.config,
      inference, *model.weights, batched, env, &workspace);
  ASSERT_EQ(batched.size(), inputs.size());
  const Activations* acts_ptr = workspace.activations.get();
  const KVCache* kv_ptr = workspace.kv_caches.data();

  std::vector<hwy::AlignedVector<float>> sub;
  HWY_DYNAMIC_DISPATCH(ComputeEmbeddingsT)(
      runtime_config, hwy::Span<const PromptInput>(inputs.data(), 2),
      model.config, inference, *model.weights, sub, env, &workspace);
  EXPECT_EQ(workspace.activations.get(), acts_ptr);
  EXPECT_EQ(workspace.kv_caches.data(), kv_ptr);
  EXPECT_GT(Cosine(batched[0], sub[0]), 0.9999);
  EXPECT_GT(Cosine(batched[1], sub[1]), 0.9999);

  for (size_t p = 0; p < inputs.size(); ++p) {
    hwy::AlignedVector<float> single;
    HWY_DYNAMIC_DISPATCH(ComputeEmbeddingT)(runtime_config, inputs[p],
                                            model.config, inference,
                                            *model.weights, single, env);
    EXPECT_EQ(single.size(), kEmbeddingGemma2Dim);
    EXPECT_EQ(batched[p].size(), kEmbeddingGemma2Dim);
    EXPECT_NEAR(NormSquared(single), 1.0, 1e-5);
    EXPECT_NEAR(NormSquared(batched[p]), 1.0, 1e-5);
    EXPECT_GT(Cosine(single, batched[p]), 0.9999)
        << "prompt " << p << " of length " << lengths[p];
  }
  EXPECT_LT(Cosine(batched[0], batched[1]), 0.999);
}

TEST(EmbeddingGemma2Test, BatchedMatchesSingleVariableLength) {
  CheckBatchedMatchesSingle({5, 40, 17, 64, 1, 29});
}

// More rows than `kMaxBatchSize`, hence several groups.
TEST(EmbeddingGemma2Test, BatchedSeveralGroups) {
  CheckBatchedMatchesSingle({1500, 1400, 1300, 7});
}

TEST(EmbeddingGemma2Test, MatryoshkaTruncation) {
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestModel model(ctx);
  InferenceArgs inference;
  inference.seq_len = 256;

  const std::vector<std::vector<int>> storage =
      MakePrompts({19, 37}, model.config.vocab_size);
  std::vector<PromptInput> inputs;
  for (const std::vector<int>& p : storage) inputs.emplace_back(p);

  hwy::AlignedVector<float> full;
  HWY_DYNAMIC_DISPATCH(ComputeEmbeddingT)(RuntimeConfig(), inputs[0],
                                          model.config, inference,
                                          *model.weights, full, env);
  ASSERT_EQ(full.size(), kEmbeddingGemma2Dim);

  for (size_t dim : {size_t{128}, size_t{256}, size_t{512}, size_t{1024}}) {
    const size_t expected_dim = HWY_MIN(dim, kEmbeddingGemma2Dim);
    RuntimeConfig cfg;
    cfg.embed_dim = dim;

    hwy::AlignedVector<float> single;
    HWY_DYNAMIC_DISPATCH(ComputeEmbeddingT)(
        cfg, inputs[0], model.config, inference, *model.weights, single, env);
    ASSERT_EQ(single.size(), expected_dim);
    EXPECT_NEAR(NormSquared(single), 1.0, 1e-5);
    EXPECT_GT(Cosine(single, hwy::Span<const float>(full.data(), expected_dim)),
              0.9999)
        << "dim=" << dim;

    std::vector<hwy::AlignedVector<float>> batched;
    HWY_DYNAMIC_DISPATCH(ComputeEmbeddingsT)(
        cfg, hwy::Span<const PromptInput>(inputs), model.config, inference,
        *model.weights, batched, env, /*workspace=*/nullptr);
    ASSERT_EQ(batched[0].size(), expected_dim);
    EXPECT_NEAR(NormSquared(batched[0]), 1.0, 1e-5);
    EXPECT_GT(Cosine(single, batched[0]), 0.9999) << "dim=" << dim;
  }
}

class StubTokenizer final : public Tokenizer {
 public:
  std::string Serialize() const override { return "stub"; }
  bool Deserialize(std::string_view) override { return true; }
  bool Encode(std::string_view, std::vector<int>& ids) const override {
    ids.push_back(1);
    return true;
  }
  bool Decode(hwy::Span<const int>, std::string&) const override {
    return true;
  }
};

TEST(EmbeddingGemma2Test, WrapVLMBoundaryTokens) {
  GemmaTokenizer tokenizer(std::make_unique<StubTokenizer>());
  GemmaChatTemplate tmpl(tokenizer, Model::EMBEDDING_GEMMA2);
  EXPECT_EQ(tmpl.WrapVLM({10, 20}, /*image_batch_size=*/3),
            (std::vector<int>{10, 20, 255999, -2, -2, -2, 258882}));
  EXPECT_EQ(tmpl.WrapVLM({}, /*image_batch_size=*/2),
            (std::vector<int>{255999, -2, -2, 258882}));
}

TEST(EmbeddingGemma2Test, VisionEmbedding) {
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestModel model(ctx, Model::EMBEDDING_GEMMA2, PromptWrapping::GEMMA_IT);

  const size_t pool_dim = model.config.vit_config.pool_dim;
  const size_t num_soft_tokens =
      model.config.vit_config.seq_len / (pool_dim * pool_dim);
  ASSERT_EQ(num_soft_tokens, 4u);

  enum class ImagePattern { kRamp, kInvertedRamp };
  auto embed_image = [&](ImagePattern pattern) {
    std::vector<float> pixels(96 * 96 * 3);
    for (size_t i = 0; i < pixels.size(); ++i) {
      const float v = static_cast<float>(i % 251);
      pixels[i] = pattern == ImagePattern::kInvertedRamp ? (255.0f - v) : v;
    }
    Image image;
    image.Set(96, 96, pixels.data());

    ImageTokens image_tokens("image_tokens",
                             Extents2D(num_soft_tokens, model.config.model_dim),
                             ctx.allocator, MatPadding::kOdd);
    image_tokens.AllocateAndAttachRowPtrs(env.row_ptrs);

    TimingInfo timing_info;
    RuntimeConfig runtime_config;
    HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(
        model.config, runtime_config, /*seq_len=*/64, *model.weights, image,
        image_tokens, env, timing_info, /*workspace=*/nullptr);
    EXPECT_EQ(image_tokens.Rows(), 4u);

    std::vector<int> prompt_vec = {BOS_ID, -2, -2, -2, -2, 10, 20, 1};
    int stream_calls = 0;
    runtime_config.batch_stream_token = [&](size_t, size_t, int, float) {
      ++stream_calls;
      return true;
    };
    InferenceArgs inference;
    inference.seq_len = 64;

    hwy::AlignedVector<float> emb;
    HWY_DYNAMIC_DISPATCH(ComputeEmbeddingT)(
        runtime_config, PromptInput(prompt_vec, &image_tokens), model.config,
        inference, *model.weights, emb, env);
    EXPECT_EQ(stream_calls, 0);
    return emb;
  };

  const hwy::AlignedVector<float> emb1 = embed_image(ImagePattern::kRamp);
  const hwy::AlignedVector<float> emb2 =
      embed_image(ImagePattern::kInvertedRamp);
  ASSERT_EQ(emb1.size(), kEmbeddingGemma2Dim);
  ASSERT_EQ(emb2.size(), kEmbeddingGemma2Dim);
  EXPECT_NEAR(NormSquared(emb1), 1.0, 1e-5);
  EXPECT_NEAR(NormSquared(emb2), 1.0, 1e-5);
  EXPECT_LT(Cosine(emb1, emb2), 0.999);
}

TEST(EmbeddingGemma2Test, VisionEmbeddingCornerCaseSizes) {
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestModel model(ctx, Model::EMBEDDING_GEMMA2, PromptWrapping::GEMMA_PT);

  const size_t pool_dim = model.config.vit_config.pool_dim;
  const size_t max_soft_tokens =
      model.config.vit_config.seq_len / (pool_dim * pool_dim);
  ASSERT_EQ(max_soft_tokens, 4u);

  // Reuse one ImageTokens buffer across shrinking and growing pooled counts.
  ImageTokens image_tokens("image_tokens",
                           Extents2D(max_soft_tokens, model.config.model_dim),
                           ctx.allocator, MatPadding::kOdd);
  image_tokens.AllocateAndAttachRowPtrs(env.row_ptrs);

  struct SizeCase {
    int width;
    int height;
  };
  // Covers very small (< patch_width), non-square, and very large images.
  const SizeCase kCases[] = {
      {1, 1},     {1, 10},    {10, 1},      {15, 15},   {100, 200},
      {200, 100}, {1024, 1024}, {4096, 16}, {16, 4096},
  };

  InferenceArgs inference;
  inference.seq_len = 64;

  for (const SizeCase& tc : kCases) {
    std::vector<float> pixels(static_cast<size_t>(tc.width) * tc.height * 3);
    for (size_t i = 0; i < pixels.size(); ++i) {
      pixels[i] = static_cast<float>(i % 251);
    }
    Image image;
    image.Set(tc.width, tc.height, pixels.data());

    TimingInfo timing_info;
    RuntimeConfig runtime_config;
    HWY_DYNAMIC_DISPATCH(GenerateImageTokensT)(
        model.config, runtime_config, /*seq_len=*/64, *model.weights, image,
        image_tokens, env, timing_info, /*workspace=*/nullptr);
    ASSERT_GT(image_tokens.Rows(), 0u) << tc.width << "x" << tc.height;
    ASSERT_LE(image_tokens.Rows(), max_soft_tokens)
        << tc.width << "x" << tc.height;

    std::vector<int> prompt_vec = {BOS_ID};
    prompt_vec.insert(prompt_vec.end(), image_tokens.Rows(), -2);
    prompt_vec.push_back(1);

    hwy::AlignedVector<float> emb;
    HWY_DYNAMIC_DISPATCH(ComputeEmbeddingT)(
        runtime_config, PromptInput(prompt_vec, &image_tokens), model.config,
        inference, *model.weights, emb, env);
    ASSERT_EQ(emb.size(), kEmbeddingGemma2Dim) << tc.width << "x" << tc.height;
    for (float v : emb) {
      ASSERT_TRUE(std::isfinite(v)) << tc.width << "x" << tc.height;
    }
    EXPECT_NEAR(NormSquared(emb), 1.0, 1e-5) << tc.width << "x" << tc.height;
  }
}

TEST(EmbeddingGemma2Test, BatchedTextOnly) {
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestModel model(ctx, Model::EMBEDDING_GEMMA2, PromptWrapping::GEMMA_IT);

  InferenceArgs inference;
  inference.seq_len = 64;
  RuntimeConfig runtime_config;

  const std::vector<int> p0 = {BOS_ID, 10, 20, 30, 1};
  const std::vector<int> p1 = {BOS_ID, 40, 50, 1};
  const std::vector<PromptInput> inputs = {{p0}, {p1}};

  hwy::AlignedVector<float> single0;
  HWY_DYNAMIC_DISPATCH(ComputeEmbeddingT)(runtime_config, inputs[0],
                                          model.config, inference,
                                          *model.weights, single0, env);
  std::vector<hwy::AlignedVector<float>> batched;
  HWY_DYNAMIC_DISPATCH(ComputeEmbeddingsT)(
      runtime_config, inputs, model.config, inference, *model.weights, batched,
      env, /*workspace=*/nullptr);
  ASSERT_EQ(batched.size(), 2u);
  EXPECT_NEAR(NormSquared(batched[0]), 1.0, 1e-5);
  EXPECT_NEAR(NormSquared(batched[1]), 1.0, 1e-5);
  EXPECT_GT(Cosine(single0, batched[0]), 0.9999);
}

ImageTokens MakeImageTokens(size_t rows, size_t cols, int offset,
                            ThreadingContext& ctx) {
  ImageTokens tokens("image_tokens", Extents2D(rows, cols), ctx.allocator,
                     MatPadding::kOdd);
  for (size_t r = 0; r < rows; ++r) {
    float* row = tokens.Row(r);
    for (size_t c = 0; c < cols; ++c) {
      row[c] =
          static_cast<float>(((r * cols + c) * 5 + offset) % 251 - 125) * 0.01f;
    }
  }
  return tokens;
}

// Verifies `GenerateBatchT` honors distinct per-query `ImageTokens` (including
// `qbatch.Size() > max_prompt_size`, which exercises the `all_text_only` guard
// in `PrefillTBatchOrQBatch`) and matches `GenerateSingleT`.
TEST(EmbeddingGemma2Test, GenerateBatchPerQueryImageTokens) {
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestModel model(ctx, Model::EMBEDDING_GEMMA2, PromptWrapping::GEMMA_PT);
  const ImageTokens img_a =
      MakeImageTokens(1, model.config.model_dim, /*offset=*/0, ctx);
  const ImageTokens img_b =
      MakeImageTokens(1, model.config.model_dim, /*offset=*/97, ctx);

  const std::vector<std::vector<int>> prompts = {
      {BOS_ID, -2, 10},
      {BOS_ID, 20, 30},
      {BOS_ID, -2, 10},
      {BOS_ID, -2, 10},
  };
  const std::vector<const ImageTokens*> images = {&img_a, nullptr, &img_b,
                                                  &img_a};
  const size_t kNumQueries = prompts.size();

  InferenceArgs inference;
  inference.seq_len = 64;
  RuntimeConfig base_rc = {
      .max_generated_tokens = 2,
      .prefill_tbatch_size = 16,
      .decode_qbatch_size = kNumQueries,
      .temperature = 0.0f,
      .top_k = 1,
      .verbosity = 0,
  };
  const AesCtrEngine engine(/*deterministic=*/true);

  std::vector<KVCache> kv_caches;
  kv_caches.reserve(kNumQueries);
  for (size_t i = 0; i < kNumQueries; ++i) {
    kv_caches.emplace_back(model.config, inference, base_rc, ctx.allocator);
  }
  AllQueries all_queries;
  for (size_t i = 0; i < kNumQueries; ++i) {
    all_queries.Append(PerQuery{
        .prompt = prompts[i],
        .image_tokens = images[i],
        .mutable_pos = 0,
        .initial_pos = 0,
        .prefix_end = 0,
        .kv_cache = kv_caches[i].ToPtr(),
    });
  }

  std::vector<std::vector<int>> batch_tokens(kNumQueries);
  RuntimeConfig batch_rc = base_rc;
  batch_rc.batch_stream_token = [&](size_t qi, size_t pos, int token, float) {
    if (pos >= prompts[qi].size()) {
      batch_tokens[qi].push_back(token);
    }
    return true;
  };
  TimingInfo timing_info;
  HWY_DYNAMIC_DISPATCH(GenerateBatchT)(model.config, batch_rc, engine,
                                       /*rng_stream_base=*/0, *model.weights,
                                       all_queries, env, timing_info);

  auto kv_row1_cosine = [](const KVCache& a, const KVCache& b) {
    const BF16* ra = a.kv_cache.Row(1);
    const BF16* rb = b.kv_cache.Row(1);
    std::vector<float> va(a.kv_cache.Cols()), vb(b.kv_cache.Cols());
    for (size_t c = 0; c < va.size(); ++c) va[c] = hwy::F32FromBF16(ra[c]);
    for (size_t c = 0; c < vb.size(); ++c) vb[c] = hwy::F32FromBF16(rb[c]);
    return Cosine(va, vb);
  };
  for (size_t i = 0; i < kNumQueries; ++i) {
    KVCache single_kv(model.config, inference, base_rc, ctx.allocator);
    std::vector<int> single_tokens;
    RuntimeConfig single_rc = base_rc;
    single_rc.batch_stream_token = [&](size_t, size_t pos, int token, float) {
      if (pos >= prompts[i].size()) {
        single_tokens.push_back(token);
      }
      return true;
    };
    TimingInfo single_ti;
    HWY_DYNAMIC_DISPATCH(GenerateSingleT)(
        PromptInput(prompts[i], images[i]), /*pos=*/0, /*prefix_end=*/0,
        model.config, single_rc, engine, /*rng_stream_base=*/0, *model.weights,
        single_kv, env, single_ti);
    ASSERT_FALSE(batch_tokens[i].empty()) << "query " << i;
    EXPECT_EQ(batch_tokens[i], single_tokens) << "query " << i;
    EXPECT_GT(kv_row1_cosine(kv_caches[i], single_kv), 0.9999) << "query " << i;
  }
  // Same text with shared image pointer matches; different image diverges.
  EXPECT_GT(kv_row1_cosine(kv_caches[0], kv_caches[3]), 0.9999);
  EXPECT_LT(kv_row1_cosine(kv_caches[0], kv_caches[2]), 0.99);
}

// Verifies mixed multimodal + text-only batched embeddings (leading -2 padding,
// shared image pointer, variable soft-token counts, and workspace reuse) match
// single-prompt `ComputeEmbeddingT`. Expects 4 lengths with lengths[0] >= 3,
// lengths[2] >= 6, and lengths[3] >= 4.
void CheckBatchedMultimodalMatchesSingle(const std::vector<size_t>& lengths,
                                         size_t seq_len) {
  ASSERT_EQ(lengths.size(), 4u);
  ThreadingContext ctx{ThreadingArgs()};
  MatMulEnv env(ctx);
  TestModel model(ctx, Model::EMBEDDING_GEMMA2, PromptWrapping::GEMMA_PT);
  const ImageTokens img_2tok =
      MakeImageTokens(2, model.config.model_dim, /*offset=*/0, ctx);
  const ImageTokens img_4tok =
      MakeImageTokens(4, model.config.model_dim, /*offset=*/97, ctx);

  std::vector<std::vector<int>> storage =
      MakePrompts(lengths, model.config.vocab_size);
  storage[0][0] = storage[0][1] = -2;
  storage[2][1] = storage[2][2] = storage[2][3] = storage[2][4] = -2;
  storage[3][1] = storage[3][2] = -2;
  const std::vector<PromptInput> inputs = {
      {storage[0], &img_2tok},
      {storage[1], nullptr},
      {storage[2], &img_4tok},
      {storage[3], &img_2tok},
  };

  InferenceArgs inference;
  inference.seq_len = seq_len;
  RuntimeConfig runtime_config;
  EmbeddingsWorkspace workspace;
  std::vector<hwy::AlignedVector<float>> text_only, batched;
  HWY_DYNAMIC_DISPATCH(ComputeEmbeddingsT)(
      runtime_config, hwy::Span<const PromptInput>(&inputs[1], 1), model.config,
      inference, *model.weights, text_only, env, &workspace);
  HWY_DYNAMIC_DISPATCH(ComputeEmbeddingsT)(
      runtime_config, inputs, model.config, inference, *model.weights, batched,
      env, &workspace);
  ASSERT_EQ(batched.size(), inputs.size());

  for (size_t i = 0; i < inputs.size(); ++i) {
    hwy::AlignedVector<float> single;
    HWY_DYNAMIC_DISPATCH(ComputeEmbeddingT)(runtime_config, inputs[i],
                                            model.config, inference,
                                            *model.weights, single, env);
    EXPECT_NEAR(NormSquared(batched[i]), 1.0, 1e-5);
    EXPECT_GT(Cosine(single, batched[i]), 0.9999) << "prompt " << i;
  }
  EXPECT_LT(Cosine(batched[0], batched[2]), 0.999);
  EXPECT_GT(Cosine(text_only[0], batched[1]), 0.9999);
}

TEST(EmbeddingGemma2Test, BatchedMultimodalMatchesSingle) {
  CheckBatchedMultimodalMatchesSingle({3, 8, 10, 6}, /*seq_len=*/64);
}

// More rows than `kMaxBatchSize`, hence several groups with length reordering.
TEST(EmbeddingGemma2Test, BatchedMultimodalSeveralGroups) {
  CheckBatchedMultimodalMatchesSingle({3, 1500, 1400, 1300}, /*seq_len=*/2048);
}

}  // namespace
}  // namespace gcpp
#endif  // HWY_ONCE
