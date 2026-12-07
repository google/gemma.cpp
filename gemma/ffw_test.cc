// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stddef.h>
#include <stdint.h>

#include <cmath>
#include <vector>

#include "gtest/gtest.h"
#include "compression/types.h"  // GEMMA_DISABLED_TARGETS
#include "gemma/activations.h"
#include "gemma/configs.h"
#include "gemma/gemma_args.h"
#include "gemma/tensor_info.h"
#include "gemma/weights.h"
#include "ops/matmul.h"
#include "util/allocator.h"
#include "util/basics.h"
#include "util/mat.h"
#include "util/threading_context.h"
#include "hwy/aligned_allocator.h"
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS GEMMA_DISABLED_TARGETS
#endif  // HWY_DISABLED_TARGETS

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gemma/ffw_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
// After highway.h
#include "compression/compress-inl.h"
#include "gemma/gemma-inl.h"
#include "util/test_util.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();
namespace gcpp {
namespace HWY_NAMESPACE {

struct TestState {
  TestState() : ctx({}), env(ctx) {}
  ThreadingContext ctx;
  std::vector<MatOwner> mat_owners;
  MatMulEnv env;
};

template <typename T>
void FillRandom(MatPtrT<T>& mat, uint64_t seed, float scale = 1.0f) {
  hwy::RandomState rng(seed);
  for (size_t r = 0; r < mat.Rows(); ++r) {
    T* row = mat.Row(r);
    for (size_t c = 0; c < mat.Cols(); ++c) {
      row[c] = hwy::ConvertScalarTo<T>(
          static_cast<float>(RandomGaussian(rng)) * scale);
    }
  }
}

// Allocates `mat` with `weight_type` and populates it from row-major float32
// `src` (`rows * cols` elements). Returns the decompressed float32 values
// actually represented by `mat` so tests can verify compressed matmul accuracy
// separately from quantization error.
std::vector<float> PopulateWeight(MatPtr& mat, Type weight_type,
                                  const std::vector<float>& src,
                                  ThreadingContext& ctx,
                                  std::vector<MatOwner>& mat_owners) {
  const size_t rows = mat.Rows();
  const size_t cols = mat.Cols();
  const size_t num = rows * cols;
  HWY_ASSERT(src.size() == num);

  mat.SetType(weight_type);
  mat.SetScale(1.0f);
  mat_owners.emplace_back();
  mat_owners.back().AllocateFor(mat, ctx.allocator, MatPadding::kPacked);

  std::vector<float> effective(num, 0.0f);
  if (weight_type == Type::kF32) {
    MatPtrT<float> mf(mat);
    for (size_t r = 0; r < rows; ++r) {
      hwy::CopyBytes(src.data() + r * cols, mf.Row(r), cols * sizeof(float));
    }
    effective = src;
  } else if (weight_type == Type::kBF16) {
    MatPtrT<BF16> mb(mat);
    for (size_t r = 0; r < rows; ++r) {
      for (size_t c = 0; c < cols; ++c) {
        const BF16 v = hwy::BF16FromF32(src[r * cols + c]);
        mb.Row(r)[c] = v;
        effective[r * cols + c] = hwy::F32FromBF16(v);
      }
    }
  } else if (weight_type == Type::kSFP) {
    MatPtrT<SfpStream> ms(mat);
    hwy::AlignedFreeUniquePtr<float[]> aligned_src =
        hwy::AllocateAligned<float>(num);
    hwy::CopyBytes(src.data(), aligned_src.get(), num * sizeof(float));
    CompressWorkingSet work;
    Compress(aligned_src.get(), num, work, ms.Span(), /*packed_ofs=*/0, ctx);

    hwy::AlignedFreeUniquePtr<float[]> decomp =
        hwy::AllocateAligned<float>(num);
    DecompressAndZeroPad(hwy::HWY_NAMESPACE::ScalableTag<float>(), ms.Span(),
                         /*packed_ofs=*/0, decomp.get(), num);
    hwy::CopyBytes(decomp.get(), effective.data(), num * sizeof(float));
  } else {
    HWY_ABORT("Unsupported weight type in ffw_test");
  }
  return effective;
}

std::vector<float> MakeRandomGaussianVec(size_t count, uint64_t seed,
                                         float scale) {
  hwy::RandomState rng(seed);
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) {
    out[i] = static_cast<float>(RandomGaussian(rng)) * scale;
  }
  return out;
}

float ScalarGelu(float x) {
  // Matches Gelu() in ops/ops-inl.h:
  // 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))).
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

void RunGatedFFW(Type weight_type, size_t batch_size) {
  TestState state;
  ModelConfig config(Model::GEMMA2_2B, weight_type, PromptWrapping::GEMMA_IT);
  config.model_dim = 64;
  config.vocab_size = 64;
  config.max_seq_len = 16;
  config.num_layers = 1;
  config.layer_configs.resize(1);
  config.attention_window_sizes = {16};
  LayerConfig& lc = config.layer_configs[0];
  lc.model_dim = 64;
  lc.ff_hidden_dim = 128;
  lc.heads = 2;
  lc.kv_heads = 2;
  lc.qkv_dim = 32;
  lc.activation = ActivationType::Gelu;
  lc.ff_biases = false;
  config.Validate();

  TensorInfoRegistry registry(config);
  LayerWeightsPtrs layer(/*layer_idx=*/0, lc, registry);
  const std::vector<float> w1_raw =
      MakeRandomGaussianVec(lc.ff_hidden_dim * lc.model_dim, 11, 0.25f);
  const std::vector<float> w2_raw =
      MakeRandomGaussianVec(lc.ff_hidden_dim * lc.model_dim, 12, 0.25f);
  const std::vector<float> lin_raw =
      MakeRandomGaussianVec(lc.model_dim * lc.ff_hidden_dim, 13, 0.25f);
  const std::vector<float> w1_eff = PopulateWeight(
      layer.gating_einsum_w1, weight_type, w1_raw, state.ctx, state.mat_owners);
  const std::vector<float> w2_eff = PopulateWeight(
      layer.gating_einsum_w2, weight_type, w2_raw, state.ctx, state.mat_owners);
  const std::vector<float> lin_eff = PopulateWeight(
      layer.linear_w, weight_type, lin_raw, state.ctx, state.mat_owners);

  Activations activations(RuntimeConfig(), config, batch_size, /*seq_len=*/16,
                          state.ctx, state.env.row_ptrs);
  activations.SetBatchSize(batch_size);
  FillRandom(activations.pre_ffw_rms_out, 14);

  FFWNoVit(layer, activations, state.env);

  for (size_t b = 0; b < batch_size; ++b) {
    std::vector<float> hidden(lc.ff_hidden_dim, 0.0f);
    for (size_t f = 0; f < lc.ff_hidden_dim; ++f) {
      float sum1 = 0.0f;
      float sum2 = 0.0f;
      for (size_t d = 0; d < lc.model_dim; ++d) {
        const float x = hwy::F32FromBF16(activations.pre_ffw_rms_out.Row(b)[d]);
        sum1 += x * w1_eff[f * lc.model_dim + d];
        sum2 += x * w2_eff[f * lc.model_dim + d];
      }
      const float c1_bf16 = hwy::F32FromBF16(hwy::BF16FromF32(sum1));
      const float c2_bf16 = hwy::F32FromBF16(hwy::BF16FromF32(sum2));
      hidden[f] =
          hwy::F32FromBF16(hwy::BF16FromF32(ScalarGelu(c1_bf16) * c2_bf16));
    }
    for (size_t d = 0; d < lc.model_dim; ++d) {
      float expected = 0.0f;
      for (size_t f = 0; f < lc.ff_hidden_dim; ++f) {
        expected += hidden[f] * lin_eff[d * lc.ff_hidden_dim + f];
      }
      EXPECT_NEAR(activations.ffw_out.Row(b)[d], expected, 1.5e-2f);
    }
  }
}

void TestGatedFFW() {
  for (const Type weight_type : {Type::kF32, Type::kSFP}) {
    for (const size_t batch_size : {size_t{1}, size_t{3}}) {
      RunGatedFFW(weight_type, batch_size);
    }
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace gcpp {
HWY_BEFORE_TEST(FfwTest);
HWY_EXPORT_AND_TEST_P(FfwTest, TestGatedFFW);
HWY_AFTER_TEST();
}  // namespace gcpp
#endif
