// Copyright 2025 Google LLC
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS GEMMA_DISABLED_TARGETS
#endif  // HWY_DISABLED_TARGETS

#include <stddef.h>
#include <stdio.h>

#include <algorithm>  // std::max
#include <cmath>      // std::abs
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "compression/types.h"
#include "gemma/activations.h"
#include "gemma/gemma.h"
#include "gemma/gemma_args.h"
#include "gemma/kv_cache.h"
#include "gemma/kv_transcoding.h"
#include "gemma/weights.h"
#include "ops/matmul.h"
#include "ops/ops.h"
#include "util/mat.h"
#include "util/test_util.h"
#include "util/threading_context.h"
#include "hwy/aligned_allocator.h"
#include "hwy/base.h"
#include "hwy/nanobenchmark.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gemma/flash_attention_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
// After highway.h
#include "compression/compress-inl.h"
#include "gemma/attention.h"
#include "gemma/configs.h"
#include "gemma/flash_attention.h"
#include "gemma/flash_attention_amx-inl.h"
#include "gemma/flash_attention_arm-inl.h"
#include "gemma/flash_attention_arm_opts.h"
#include "gemma/tiled_attention.h"
#include "ops/ops-inl.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();
namespace gcpp {
namespace HWY_NAMESPACE {

// Old attention implementation for comparison, formerly in gemma/attention.cc.

// Computes Q.K scores, which are "logits" (or scores) stored to att.
// `k` is a strided view of the kv cache with dimensions [seq_len, qkv_dim].
static HWY_INLINE void QDotK(const size_t start_pos, const size_t last_pos,
                             const hwy::Divisor& div_seq_len,
                             const float* HWY_RESTRICT q,
                             const MatPtrT<KV_t>& k, float* HWY_RESTRICT att,
                             ThreadingContext& ctx, const size_t worker) {
  GCPP_ZONE(ctx, worker, Zones::kGenAttentionQDotK);
  const hn::ScalableTag<BF16> dbf;
  const size_t qkv_dim = k.Cols();
  HWY_ALIGN BF16 q_bf[kMaxQKVDim];

  CompressPerThread tls;
  const hn::ScalableTag<float> df;
  CompressTraits<BF16>::Compress(df, q, qkv_dim, tls, MakeSpan(q_bf, qkv_dim),
                                 0);

  // --seq_len must be large enough to avoid wraparound.
  HWY_DASSERT(last_pos < static_cast<size_t>(div_seq_len.GetDivisor()));
  for (size_t pos = start_pos; pos <= last_pos; ++pos) {
    const float score =
        Dot(dbf, MakeConstSpan(q_bf, qkv_dim), 0, k.Row(pos), qkv_dim);
    att[pos] = score;
  }
}

// Accumulates the sum of v (from `kv_cache`) * probability (`att`) into
// `att_out`. Equivalent in gemma/modules.py:
// encoded = jnp.einsum('BTNS,BSNH->BTNH', probs, value_proj)
// `v` is a strided view of the kv cache with dimensions [seq_len, qkv_dim].
static HWY_INLINE void WeightedSumV(
    const size_t start_pos, const size_t last_pos,
    const hwy::Divisor& div_seq_len, const float* HWY_RESTRICT att,
    const MatPtrT<KV_t>& v, float* HWY_RESTRICT att_out, ThreadingContext& ctx,
    const size_t worker) {
  // --seq_len must be large enough to avoid wraparound.
  HWY_DASSERT(last_pos < static_cast<size_t>(div_seq_len.GetDivisor()));
  // TODO: replace with MatMul(att, v) after it supports non-transposed B.
  MulByConstTo(att[start_pos], v.Row(start_pos), att_out, v.Cols(), ctx,
               worker);
  for (size_t pos = start_pos + 1; pos <= last_pos; ++pos) {
    MulByConstAndAdd(att[pos], v.Row(pos), att_out, v.Cols());
  }
}

// Calculates the attention outputs for a single q, which may be updated
// in place for RMSNorm.
void SingleDotSoftmaxWeightedSum(
    const size_t q_pos, const size_t kv_start_pos, const size_t kv_last_pos,
    float* HWY_RESTRICT q, const MatPtrT<KV_t>& k, const MatPtrT<KV_t>& v,
    const MatPtr& query_norm_scale, const size_t layer_idx,
    const AttentionActivationsPtrs& activations, float* HWY_RESTRICT att,
    float* HWY_RESTRICT att_out, const SMOptions& sm_options,
    ThreadingContext& ctx, const size_t worker) {
  const float att_cap = activations.config.att_cap;
  const float query_scale = activations.query_scale;
  // --seq_len must be large enough to avoid wraparound.
  HWY_DASSERT(kv_last_pos < activations.SeqLen());
  const LayerConfig& layer_config = activations.config.layer_configs[layer_idx];

  // Apply rope and scaling to Q.
  if (query_norm_scale.HasPtr()) {
    CallUpcasted(&query_norm_scale, [&](const auto* weights_t) {
      RMSNormInplace(weights_t->PackedScale1(), /*w_ofs=*/0, q,
                     layer_config.qkv_dim, ctx, worker);
    });
  }

  PositionalEncodingQK(q, layer_idx, activations, ctx, worker, q_pos,
                       query_scale);

  QDotK(kv_start_pos, kv_last_pos, activations.div_seq_len, q, k, att, ctx,
        worker);

  // SoftMax with optional SoftCap yields "probabilities" in att.
  const Logits logits(att, kv_last_pos + 1);
  MaybeLogitsSoftCap(att_cap, logits, ctx, worker);
  Softmax(logits, ctx, worker, /*temperature=*/1.0f, sm_options);

  WeightedSumV(kv_start_pos, kv_last_pos, activations.div_seq_len, att, v,
               att_out, ctx, worker);
}

void DotSoftmaxWeightedSum(const size_t num_tokens, const size_t layer_idx,
                           const MatPtr& query_norm_scale,
                           AttentionActivationsPtrs& activations,
                           MatPtrT<float> att_storage, QBatch& qbatch,
                           ThreadingContext& ctx) {
  GCPP_ZONE(ctx, 0, Zones::kGenAttentionDotSoftmaxWeightedSumInclusive);

  const hwy::Divisor div_qbatch(qbatch.Size());
  const LayerConfig& layer_config = activations.config.layer_configs[layer_idx];
  const size_t qkv_dim = layer_config.qkv_dim;

  // A "head group" in the context of GQA refers to a collection of query
  // heads that share the same key and value heads.
  const size_t kHeadGroups = layer_config.heads / layer_config.kv_heads;

  const size_t cache_layer_size = layer_config.CacheLayerSize();
  const size_t seq_len = activations.SeqLen();
  const hwy::Divisor div_heads(layer_config.heads);

  // For each head/token/query, compute Q.K, softmax, and weighted V.
  const auto func = [&](const size_t task, size_t worker) HWY_ATTR {
    const size_t tq_idx = div_heads.Divide(task);
    const size_t head = div_heads.Remainder(task);
    GCPP_ZONE(ctx, worker, Zones::kGenAttentionDotSoftmaxWeightedSumPar);

    const size_t qi = div_qbatch.Remainder(tq_idx);
    const size_t token_idx = div_qbatch.Divide(tq_idx);
    auto& kv_cache = qbatch.KV(qi).kv_cache;

    // Find the token position in the query and calculate
    // the range of cache positions to attend to.
    const size_t pos = qbatch.Pos(qi) + token_idx;
    const size_t start_pos = StartPos(pos, activations.config, layer_idx);
    size_t last_pos = pos;
    const size_t prefix_end = qbatch.PrefixEnd(qi);
    if (prefix_end > 0 && prefix_end - 1 > last_pos) {
      // last_pos in QDotK and WeightedSumV is inclusive.
      last_pos = prefix_end - 1;
    }

    float* HWY_RESTRICT q = activations.q.Row(tq_idx) + head * qkv_dim;
    float* HWY_RESTRICT att = att_storage.Row(tq_idx) + head * seq_len;
    float* HWY_RESTRICT att_out =
        activations.att_out.Row(tq_idx) + head * qkv_dim;
    SMOptions sm_options{.max_out = activations.softmax_max.Row(tq_idx) + head,
                         .d_out = activations.softmax_d.Row(tq_idx) + head};

    // Make strided read-only views into the kv cache for
    // this query and head.
    const size_t head_offset = (head / kHeadGroups) * qkv_dim * 2;
    const size_t layer_offset =
        qbatch.KV(qi).cache ? qbatch.KV(qi).cache->layer_flat_offsets[layer_idx]
                            : layer_idx * cache_layer_size;
    const size_t kv_head_offset = layer_offset + head_offset;
    MatPtrT<KV_t> k("k_view", Extents2D(seq_len, qkv_dim));
    k.SetPtr(kv_cache.Row(0) + kv_head_offset, kv_cache.Stride());
    MatPtrT<KV_t> v("v_view", Extents2D(seq_len, qkv_dim));
    v.SetPtr(kv_cache.Row(0) + kv_head_offset + qkv_dim, kv_cache.Stride());

    constexpr size_t offset = 0;  // placeholder, do not remove
    SingleDotSoftmaxWeightedSum(pos + offset, start_pos, last_pos, q, k, v,
                                query_norm_scale, layer_idx, activations, att,
                                att_out, sm_options, ctx, worker);
  };

  {
    PROFILER_ZONE("Gen.Attention.DotSoftmax.ForkJoin");
    // Full parallelism is helpful, kAcrossClusters is insufficient.
    HierarchicalParallelFor(
        num_tokens * div_qbatch.GetDivisor() * layer_config.heads, ctx,
        Callers::kAttDotSoftmaxWeightedSum, func);
  }
}

using FloatPtr = hwy::AlignedFreeUniquePtr<float[]>;

template <typename T>
void SetMat(const size_t offset, MatPtrT<T>& mat) {
  const size_t kOuter = mat.Extents().rows;
  const size_t kInner = mat.Extents().cols;
  const float i_scale = 1.0f / kInner;
  const float j_scale = 1.0f / kOuter;
  for (size_t i = 0; i < kOuter; ++i) {
    T* HWY_RESTRICT row = mat.Row(i);
    for (size_t j = 0; j < kInner; ++j) {
      row[j] = hwy::ConvertScalarTo<T>(
          static_cast<float>((i * kInner * i_scale + (j + offset) * j_scale)));
    }
  }
}

std::unique_ptr<MatStorageT<float>> MakeCopyOfMat(const MatPtrT<float>& mat,
                                                  const Allocator& allocator) {
  auto copy = std::make_unique<MatStorageT<float>>("TestMat", mat.Extents(),
                                                   allocator, MatPadding::kOdd);
  CopyMat(mat, *copy);
  return copy;
}

void AssertClose(const MatPtrT<float>& a, const MatPtrT<float>& b) {
  size_t failures = 0;
  // Avoid comparing the padding bytes, which are uninitialized.
  for (size_t r = 0; r < a.Rows(); ++r) {
    const float* HWY_RESTRICT a_row = a.Row(r);
    const float* HWY_RESTRICT b_row = b.Row(r);
    for (size_t c = 0; c < a.Cols(); ++c) {
      float rel_abs_delta = std::abs(a_row[c] - b_row[c]);
      if (rel_abs_delta > 0.0f) {
        rel_abs_delta /= std::max(std::abs(a_row[c]), std::abs(b_row[c]));
      }
      if (rel_abs_delta >= 1.5e-3) {
        if (failures < 5) {
          EXPECT_LT(rel_abs_delta, 1.5e-3)
              << "a[" << r << "," << c << "]=" << a_row[c] << ", b[" << r << ","
              << c << "]=" << b_row[c];
        }
        failures++;
      }
    }
  }
  if (failures > 5) {
    ADD_FAILURE() << "Truncated " << (failures - 5)
                  << " additional failures in AssertClose.";
  }
}

enum class TestDataDistribution {
  kPositiveRamp,
  kGaussian,
  kGaussianWithOutliers,
};

template <typename T>
void PopulateTestKVCache(
    MatStorageT<T>& kv, gcpp::KVEncoding encoding, size_t qkv_dim,
    TestDataDistribution dist = TestDataDistribution::kPositiveRamp) {
  gcpp::DecodedTile tile(qkv_dim, gcpp::KVCache::kTileSize);

  size_t num_tiles = kv.Rows();
  if (dist == TestDataDistribution::kPositiveRamp) {
    float unpredictable = hwy::Unpredictable1() * 0.01f;
    for (size_t tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
      for (size_t in_tile = 0; in_tile < gcpp::KVCache::kTileSize; ++in_tile) {
        size_t i = tile_idx * gcpp::KVCache::kTileSize + in_tile;
        for (size_t j = 0; j < qkv_dim; ++j) {
          tile.k_elem(in_tile, j) = unpredictable * (i + 1) / (j + 1);
          tile.v_elem(in_tile, j) = unpredictable * 2 * (i + 1) / (j + 1);
        }
      }
      size_t row_bytes = kv.Cols() * sizeof(T);
      HWY_ASSERT(gcpp::EncodeTile(
          encoding, tile, qkv_dim,
          hwy::Span<char>(reinterpret_cast<char*>(kv.Row(tile_idx)),
                          row_bytes)));
    }
    return;
  }

  std::mt19937 rng_k(12345);
  std::mt19937 rng_v(67890);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::bernoulli_distribution outlier_dist(0.01);
  std::bernoulli_distribution sign_dist(0.5);

  for (size_t tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
    for (size_t in_tile = 0; in_tile < gcpp::KVCache::kTileSize; ++in_tile) {
      size_t i = tile_idx * gcpp::KVCache::kTileSize + in_tile;
      float token_scale = 1.0f;
      if (dist == TestDataDistribution::kGaussianWithOutliers &&
          (i == 2 || i == 7 || i == 35)) {
        token_scale = 10.0f;
      }
      for (size_t j = 0; j < qkv_dim; ++j) {
        float k_val = norm_dist(rng_k);
        float v_val = norm_dist(rng_v);
        if (dist == TestDataDistribution::kGaussianWithOutliers) {
          if (outlier_dist(rng_k)) {
            k_val *= (sign_dist(rng_k) ? 20.0f : -20.0f);
          }
          if (outlier_dist(rng_v)) {
            v_val *= (sign_dist(rng_v) ? 20.0f : -20.0f);
          }
        }
        tile.k_elem(in_tile, j) = k_val * token_scale;
        tile.v_elem(in_tile, j) = v_val * token_scale;
      }
    }
    size_t row_bytes = kv.Cols() * sizeof(T);
    HWY_ASSERT(gcpp::EncodeTile(
        encoding, tile, qkv_dim,
        hwy::Span<char>(reinterpret_cast<char*>(kv.Row(tile_idx)),
                        row_bytes)));
  }
}

AlignedFloatVector PopulateTestQueries(
    size_t num_queries, size_t qkv_dim,
    TestDataDistribution dist = TestDataDistribution::kPositiveRamp) {
  AlignedFloatVector q_all(num_queries * qkv_dim);
  if (dist == TestDataDistribution::kPositiveRamp) {
    const float unpredictable_factor = 0.01f * hwy::Unpredictable1();
    for (size_t i = 0; i < num_queries; ++i) {
      for (size_t j = 0; j < qkv_dim; ++j) {
        q_all[i * qkv_dim + j] = unpredictable_factor * (i + 1) / (j + 1);
      }
    }
    return q_all;
  }

  std::mt19937 rng(13579);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::bernoulli_distribution outlier_dist(0.01);
  std::bernoulli_distribution sign_dist(0.5);
  // As in real usage.
  const float query_scale = 1.0f / std::sqrt(static_cast<float>(qkv_dim));

  for (size_t i = 0; i < num_queries; ++i) {
    for (size_t j = 0; j < qkv_dim; ++j) {
      float val = norm_dist(rng);
      if (dist == TestDataDistribution::kGaussianWithOutliers &&
          outlier_dist(rng)) {
        val *= (sign_dist(rng) ? 20.0f : -20.0f);
      }
      q_all[i * qkv_dim + j] = val * query_scale;
    }
  }
  return q_all;
}

struct AttentionTestEnv {
  AttentionTestEnv(size_t num_queries, size_t kv_seq_len, size_t qkv_dim,
                   AttentionImpl attention_impl);
};

void TestFlashAttention(size_t target_parallelism,
                        AttentionImpl attention_impl) {
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);
  constexpr size_t kSeqLen = 1024;
  ModelConfig config(Model::GEMMA2_2B, Type::kF32, PromptWrapping::GEMMA_PT);
  config.att_cap = 1024.0f;
  TensorInfoRegistry tensor_info_registry(config);
  const LayerConfig& layer_config = config.layer_configs[0];
  const LayerWeightsPtrs layers(0, layer_config, tensor_info_registry);
  InferenceArgs inference_args;
  // attention_impl must be old in order for the att intermediate to be
  // allocated for the old attention.
  inference_args.attention_impl = "old";
  RuntimeConfig runtime_config;
  inference_args.CopyTo(runtime_config);
  KVCache kv_cache(config, inference_args, ctx.allocator);
  MatMulEnv env(ctx);
  Activations activations(runtime_config, config,
                          runtime_config.prefill_tbatch_size, kv_cache.SeqLen(),
                          env.ctx, env.row_ptrs);
  std::vector<int> tokens(kSeqLen);
  std::iota(tokens.begin(), tokens.end(), 1);
  PromptTokens prompt(tokens);
  AllQueries all_queries(hwy::Span<const PromptTokens>(&prompt, 1),
                         hwy::Span<KVCache>(&kv_cache, 1));
  QBatch qbatch(/*start=*/0, /*max_size=*/kSeqLen, all_queries);
  const size_t batch_size = kSeqLen;
  std::vector<hwy::AlignedFreeUniquePtr<uint8_t*[]>> row_ptrs;
  AttentionActivations attention_storage(
      config, layer_config, batch_size, kSeqLen, runtime_config,
      ctx.pools.MaxWorkers(), ctx.allocator, row_ptrs);
  AttentionActivationsPtrs att_activations(config, kSeqLen, attention_storage);
  MatStorageT<float> att("att",
                         Extents2D(batch_size, layer_config.heads * kSeqLen),
                         ctx.allocator, MatPadding::kOdd);
  const size_t qkv_dim = layer_config.qkv_dim;
  ASSERT_EQ(qkv_dim, 256);
  const hwy::Divisor div_qbatch(qbatch.Size());
  // A "head group" in the context of GQA refers to a collection of query
  // heads that share the same key and value heads.
  const size_t kHeadGroups = layer_config.heads / layer_config.kv_heads;
  const size_t seq_len =
      static_cast<size_t>(att_activations.div_seq_len.GetDivisor());
  using DF = hn::ScalableTag<float>;
  const DF df;
  const size_t kNF = hn::Lanes(df);
  MaybeReshapeCache(qbatch.KV(0).cache->KOrVDefaultCols(), kNF,
                    qbatch.KV(0).k_cache);
  MaybeReshapeCache(qbatch.KV(0).cache->KOrVDefaultCols(), kNF,
                    qbatch.KV(0).v_cache);
  auto& kvc = qbatch.KV(0).kv_cache;
  const size_t kFloatsPerTile = 2 * kNF;
  for (size_t h = 0; h < layer_config.heads; ++h) {
    // Make strided views into the kv cache for
    // this query and head.
    const size_t head_offset = (h / kHeadGroups) * qkv_dim * 2;
    MatPtrT<KV_t> k("k_view", Extents2D(seq_len, qkv_dim));
    k.SetPtr(kvc.Row(0) + head_offset, kvc.Stride());
    MatPtrT<KV_t> v("v_view", Extents2D(seq_len, qkv_dim));
    v.SetPtr(kvc.Row(0) + head_offset + qkv_dim, kvc.Stride());
    SetMat(h + layer_config.heads, k);
    SetMat(h + layer_config.heads * 2, v);
    for (size_t p = 0; p < tokens.size(); ++p) {
      KV_t* HWY_RESTRICT k_src = k.Row(p);
      KV_t* HWY_RESTRICT k_dest =
          qbatch.KV(0).k_cache.Row(p / kFloatsPerTile) +
          qbatch.KV(0).cache->KOffset(0, h / kHeadGroups, kNF, p);
      KV_t* HWY_RESTRICT v_dest =
          qbatch.KV(0).v_cache.Row(p / kFloatsPerTile) +
          qbatch.KV(0).cache->VOffset(0, h / kHeadGroups, kNF, p);

      TransposeKVCacheRow(k_src, k_dest, v_dest, qkv_dim);
    }
  }
  SetMat(1, att_activations.q);
  DotSoftmaxWeightedSum(tokens.size(), 0, layers.query_norm_scale,
                        att_activations, att, qbatch, ctx);
  // Copy the output to saved_att to allow for comparison.
  auto saved_att = MakeCopyOfMat(att_activations.att_out, ctx.allocator);
  SetMat(1, att_activations.q);
  const size_t total_tasks =
      tokens.size() * div_qbatch.GetDivisor() * layer_config.heads;
  const size_t kVTileSize = GetVTileSize(kNF, kHeadGroups, tokens.size(),
                                         total_tasks, target_parallelism);
  printf("FlashAttention: parallelism=%zu, kNF=%zu, kVTileSize=%zu, mode %s\n",
         target_parallelism, kNF, kVTileSize,
         GetAttentionImplName(attention_impl).c_str());
  FlashAttention(tokens.size(), target_parallelism, 0, layers.query_norm_scale,
                 att_activations, qbatch, ctx, attention_impl);
  AssertClose(att_activations.att_out, *saved_att);
  ctx.profiler.PrintResults();
}

void TestAttention() {
  TestFlashAttention(8192, AttentionImpl::kFlash);
  TestFlashAttention(2048, AttentionImpl::kFlash);
  TestFlashAttention(256, AttentionImpl::kFlash);
}

const std::vector<float> exp_denominator_sums_gold = {
    58.722088f, 58.445938f, 58.17153f,  57.89886f,
    58.580994f, 58.302643f, 58.026085f, 57.751308f};
const std::vector<float> max_logits_gold = {
    0.009613638f, 0.019227259f, 0.02884084f, 0.038454376f,
    0.04888253f,  0.058658823f, 0.06843502f, 0.078211054f};
const std::vector<float> att_out_gold = {
    0.600945, 0.300472, 0.200315, 0.150236, 0.120189, 0.100158, 0.085849,
    0.075118, 0.066772, 0.060095, 0.054631, 0.050079, 0.046227, 0.042925,
    0.040063, 0.037559, 0.035350, 0.033386, 0.031629, 0.030047, 0.028616,
    0.027316, 0.026128, 0.025039, 0.024038, 0.023113, 0.022257, 0.021462,
    0.020722, 0.020032, 0.019385, 0.018780, 0.018210, 0.017675, 0.017170,
    0.016693, 0.016242, 0.015814, 0.015409, 0.015024, 0.014657, 0.014308,
    0.013975, 0.013658, 0.013354, 0.013064, 0.012786, 0.012520, 0.012264,
    0.012019, 0.011783, 0.011557, 0.011339, 0.011129, 0.010926, 0.010731,
    0.010543, 0.010361, 0.010186, 0.010016, 0.009852, 0.009693, 0.009539,
    0.009390, 0.601890, 0.300945, 0.200630, 0.150473, 0.120378, 0.100315,
    0.085984, 0.075236, 0.066877, 0.060189, 0.054717, 0.050158, 0.046299,
    0.042992, 0.040126, 0.037618, 0.035405, 0.033438, 0.031678, 0.030095,
    0.028661, 0.027359, 0.026169, 0.025079, 0.024076, 0.023150, 0.022292,
    0.021496, 0.020755, 0.020063, 0.019416, 0.018809, 0.018239, 0.017703,
    0.017197, 0.016719, 0.016267, 0.015839, 0.015433, 0.015047, 0.014680,
    0.014331, 0.013997, 0.013679, 0.013375, 0.013085, 0.012806, 0.012539,
    0.012283, 0.012038, 0.011802, 0.011575, 0.011356, 0.011146, 0.010943,
    0.010748, 0.010559, 0.010377, 0.010202, 0.010032, 0.009867, 0.009708,
    0.009554, 0.009405, 0.602835, 0.301418, 0.200945, 0.150709, 0.120567,
    0.100473, 0.086119, 0.075354, 0.066982, 0.060284, 0.054803, 0.050236,
    0.046372, 0.043060, 0.040189, 0.037677, 0.035461, 0.033491, 0.031728,
    0.030142, 0.028706, 0.027402, 0.026210, 0.025118, 0.024113, 0.023186,
    0.022327, 0.021530, 0.020787, 0.020095, 0.019446, 0.018839, 0.018268,
    0.017730, 0.017224, 0.016745, 0.016293, 0.015864, 0.015457, 0.015071,
    0.014703, 0.014353, 0.014019, 0.013701, 0.013396, 0.013105, 0.012826,
    0.012559, 0.012303, 0.012057, 0.011820, 0.011593, 0.011374, 0.011164,
    0.010961, 0.010765, 0.010576, 0.010394, 0.010218, 0.010047, 0.009883,
    0.009723, 0.009569, 0.009419, 0.603780, 0.301890, 0.201260, 0.150945,
    0.120756, 0.100630, 0.086254, 0.075473, 0.067087, 0.060378, 0.054889,
    0.050315, 0.046445, 0.043127, 0.040252, 0.037736, 0.035516, 0.033543,
    0.031778, 0.030189, 0.028751, 0.027445, 0.026251, 0.025158, 0.024151,
    0.023222, 0.022362, 0.021564, 0.020820, 0.020126, 0.019477, 0.018868,
    0.018296, 0.017758, 0.017251, 0.016772, 0.016318, 0.015889, 0.015482,
    0.015095, 0.014726, 0.014376, 0.014041, 0.013722, 0.013417, 0.013126,
    0.012846, 0.012579, 0.012322, 0.012076, 0.011839, 0.011611, 0.011392,
    0.011181, 0.010978, 0.010782, 0.010593, 0.010410, 0.010234, 0.010063,
    0.009898, 0.009738, 0.009584, 0.009434, 0.614887, 0.307443, 0.204962,
    0.153722, 0.122977, 0.102481, 0.087841, 0.076861, 0.068321, 0.061489,
    0.055899, 0.051241, 0.047299, 0.043920, 0.040992, 0.038430, 0.036170,
    0.034160, 0.032362, 0.030744, 0.029280, 0.027949, 0.026734, 0.025620,
    0.024595, 0.023649, 0.022774, 0.021960, 0.021203, 0.020496, 0.019835,
    0.019215, 0.018633, 0.018085, 0.017568, 0.017080, 0.016619, 0.016181,
    0.015766, 0.015372, 0.014997, 0.014640, 0.014300, 0.013975, 0.013664,
    0.013367, 0.013083, 0.012810, 0.012549, 0.012298, 0.012057, 0.011825,
    0.011602, 0.011387, 0.011180, 0.010980, 0.010787, 0.010601, 0.010422,
    0.010248, 0.010080, 0.009918, 0.009760, 0.009608, 0.615864, 0.307932,
    0.205288, 0.153966, 0.123173, 0.102644, 0.087981, 0.076983, 0.068429,
    0.061586, 0.055988, 0.051322, 0.047374, 0.043990, 0.041058, 0.038491,
    0.036227, 0.034215, 0.032414, 0.030793, 0.029327, 0.027994, 0.026777,
    0.025661, 0.024635, 0.023687, 0.022810, 0.021995, 0.021237, 0.020529,
    0.019867, 0.019246, 0.018663, 0.018114, 0.017596, 0.017107, 0.016645,
    0.016207, 0.015791, 0.015397, 0.015021, 0.014663, 0.014322, 0.013997,
    0.013686, 0.013388, 0.013103, 0.012830, 0.012569, 0.012317, 0.012076,
    0.011844, 0.011620, 0.011405, 0.011198, 0.010998, 0.010805, 0.010618,
    0.010438, 0.010264, 0.010096, 0.009933, 0.009776, 0.009623, 0.616841,
    0.308421, 0.205614, 0.154210, 0.123368, 0.102807, 0.088120, 0.077105,
    0.068538, 0.061684, 0.056076, 0.051403, 0.047449, 0.044060, 0.041123,
    0.038553, 0.036285, 0.034269, 0.032465, 0.030842, 0.029373, 0.028038,
    0.026819, 0.025702, 0.024674, 0.023725, 0.022846, 0.022030, 0.021270,
    0.020561, 0.019898, 0.019276, 0.018692, 0.018142, 0.017624, 0.017134,
    0.016671, 0.016233, 0.015816, 0.015421, 0.015045, 0.014687, 0.014345,
    0.014019, 0.013708, 0.013410, 0.013124, 0.012851, 0.012589, 0.012337,
    0.012095, 0.011862, 0.011639, 0.011423, 0.011215, 0.011015, 0.010822,
    0.010635, 0.010455, 0.010281, 0.010112, 0.009949, 0.009791, 0.009638,
    0.617818, 0.308909, 0.205939, 0.154455, 0.123564, 0.102970, 0.088260,
    0.077227, 0.068646, 0.061782, 0.056165, 0.051485, 0.047524, 0.044130,
    0.041188, 0.038614, 0.036342, 0.034323, 0.032517, 0.030891, 0.029420,
    0.028083, 0.026862, 0.025742, 0.024713, 0.023762, 0.022882, 0.022065,
    0.021304, 0.020594, 0.019930, 0.019307, 0.018722, 0.018171, 0.017652,
    0.017162, 0.016698, 0.016258, 0.015841, 0.015445, 0.015069, 0.014710,
    0.014368, 0.014041, 0.013729, 0.013431, 0.013145, 0.012871, 0.012609,
    0.012356, 0.012114, 0.011881, 0.011657, 0.011441, 0.011233, 0.011032,
    0.010839, 0.010652, 0.010471, 0.010297, 0.010128, 0.009965, 0.009807,
    0.009653};

// Compares against goldens computed from kPositiveRamp data.
template <typename KV_T>
void RunTiledFlashAttentionTest(gcpp::KVEncoding kv_encoding,
                                AttentionImpl attention_impl, float tol,
                                float tol_exp, float tol_max,
                                float att_cap = 10.0f) {
  size_t qkv_dim = 64;
  size_t kv_seq_len = 60;  // number of tokens we will attend to.
  // Not divisible by tiles size to test the padding logic.
  size_t padded_kv_seq_len =
      hwy::RoundUpTo(kv_seq_len, gcpp::KVCache::kTileSize);
  size_t num_queries = 8;
  size_t num_queries_per_timestep = 4;
  size_t num_tokens = num_queries / num_queries_per_timestep;
  size_t kv_seq_end =
      kv_seq_len - hwy::DivCeil(num_queries, num_queries_per_timestep);
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);

  size_t num_tiles = padded_kv_seq_len / gcpp::KVCache::kTileSize;
  size_t tile_size_bytes = *gcpp::GetTileSizeBytes(kv_encoding, qkv_dim);
  size_t tile_size_in_elements = tile_size_bytes / sizeof(KV_T);

  MatStorageT<KV_T> kv("kv", Extents2D(num_tiles, tile_size_in_elements),
                       ctx.allocator, MatPadding::kPacked);
  PopulateTestKVCache(kv, kv_encoding, qkv_dim);

  AlignedFloatVector q_all = PopulateTestQueries(num_queries, qkv_dim);

  MatStorageT<float> att_out("att_out", Extents2D(num_queries, qkv_dim),
                             ctx.allocator, MatPadding::kPacked);
  using DF = hn::ScalableTag<float>;
  const DF df;
  HWY_LANES_CONSTEXPR size_t lanes = hn::Lanes(df);
  size_t num_queries_rounded_to_lanes = hwy::RoundUpTo(num_queries, lanes);
  std::vector<float> exp_denominator_sums(num_queries_rounded_to_lanes);
  std::vector<float> max_logits(num_queries_rounded_to_lanes);
  for (size_t i = 0; i < num_queries; ++i) {
    hwy::ZeroBytes(att_out.Row(i),
                   qkv_dim * sizeof(decltype(att_out.Row(i)[0])));
    exp_denominator_sums[i] = 0.0f;
    max_logits[i] = -std::numeric_limits<float>::max() / 2.0f;
  }
  std::vector<size_t, hwy::AlignedAllocator<size_t>> start_pos_per_query;
  std::vector<size_t, hwy::AlignedAllocator<size_t>> last_pos_per_query;
  start_pos_per_query.reserve(num_queries);
  last_pos_per_query.reserve(num_queries);
  for (size_t token_idx = 0; token_idx < num_tokens; ++token_idx) {
    ssize_t query_last_pos = kv_seq_end + token_idx;
    ssize_t query_start_pos =
        std::max(query_last_pos - 100000 + 1, static_cast<ssize_t>(0));
    for (size_t q_head_idx = 0; q_head_idx < num_queries_per_timestep;
         ++q_head_idx) {
      start_pos_per_query.push_back(query_start_pos);
      last_pos_per_query.push_back(query_last_pos);
    }
  }

  hwy::Span<const MatPtr> kvs(&kv, 1);

  if (attention_impl == AttentionImpl::kFlashTransposedQsBF16) {
    std::vector<BF16, hwy::AlignedAllocator<BF16>> bf16_queries(num_queries *
                                                                qkv_dim);
    CompressQueriesBF16Contiguous(q_all.data(), qkv_dim, num_queries,
                                  bf16_queries.data());

    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsBF16(
        kvs, num_queries, bf16_queries.data(),
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  } else if (attention_impl == AttentionImpl::kFlashTransposedQsInt16) {
    std::vector<int16_t, hwy::AlignedAllocator<int16_t>> int16_queries(
        num_queries * qkv_dim);
    AlignedFloatVector q_scales(num_queries);
    CompressQueriesInt16Contiguous(q_all.data(), qkv_dim, num_queries,
                                   int16_queries.data(), q_scales.data());

    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsInt16(
        kvs, num_queries, int16_queries.data(), q_scales,
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  } else if (attention_impl == AttentionImpl::kFlashTransposedQsInt8) {
    std::vector<int8_t, hwy::AlignedAllocator<int8_t>> int8_queries(
        num_queries * qkv_dim);
    AlignedFloatVector q_scales(num_queries);
    CompressQueriesUint8Contiguous(q_all.data(), qkv_dim, num_queries,
                                   int8_queries.data(), q_scales.data());

    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsInt8(
        kvs, num_queries, int8_queries.data(), q_scales,
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  } else if (attention_impl == AttentionImpl::kInt8MatrixAccumulation) {
    size_t num_queries_rounded = hwy::RoundUpTo(num_queries, 2);
    hwy::AlignedVector<int8_t> int8_queries(num_queries_rounded * qkv_dim);
    hwy::AlignedVector<float> q_scales(num_queries_rounded);
    CompressAndQuantizeQueriesMatrixAccumulationInt8(
        q_all.data(), int8_queries.data(), q_scales.data(), num_queries,
        qkv_dim);

    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulationInt8(
        kvs, num_queries, int8_queries.data(), q_scales,
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  } else if (attention_impl == AttentionImpl::kFlashMatrixAccumulation) {
    size_t num_queries_rounded = hwy::RoundUpTo(num_queries, 2);
    hwy::AlignedVector<BF16> bf16_queries(num_queries_rounded * qkv_dim);
    CompressAndTransposeQueriesMatrixAccumulation(
        q_all.data(), bf16_queries.data(), num_queries, qkv_dim);

    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulation(
        kvs, num_queries, bf16_queries.data(),
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  } else if (attention_impl == AttentionImpl::kFlashAMX) {
    std::vector<BF16, hwy::AlignedAllocator<BF16>> bf16_queries(num_queries *
                                                                qkv_dim);
    CompressQueriesBF16Contiguous(q_all.data(), qkv_dim, num_queries,
                                  bf16_queries.data());

    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsAMX(
        kvs, num_queries, bf16_queries.data(),
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data());
  } else if (attention_impl == AttentionImpl::kFlashAMXInt8) {
    std::vector<int8_t, hwy::AlignedAllocator<int8_t>> int8_queries(
        num_queries * qkv_dim);
    AlignedFloatVector q_scales(num_queries);
    CompressQueriesInt8Contiguous(q_all.data(), qkv_dim, num_queries,
                                  int8_queries.data(), q_scales.data());

    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsAMXInt8(
        kvs, num_queries, int8_queries.data(), q_scales,
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  } else {
    DispatchTileFlashAttentionReturnExpSumsAndMaxLogits(
        kvs, num_queries, q_all.data(),
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  }

  // PrintMatPtr(att_out);
  size_t failures = 0;
  for (size_t i = 0; i < num_queries; ++i) {
    std::cerr << "exp_d: " << exp_denominator_sums[i]
              << " max_logit: " << max_logits[i] << std::endl;

    float diff_exp =
        std::abs(exp_denominator_sums[i] - exp_denominator_sums_gold[i]);
    if (diff_exp >= tol_exp) {
      if (failures < 5) {
        EXPECT_NEAR(exp_denominator_sums[i], exp_denominator_sums_gold[i],
                    tol_exp)
            << "i=" << i;
      }
      failures++;
    }

    float diff_max = std::abs(max_logits[i] - max_logits_gold[i]);
    if (diff_max >= tol_max) {
      if (failures < 5) {
        EXPECT_NEAR(max_logits[i], max_logits_gold[i], tol_max) << "i=" << i;
      }
      failures++;
    }

    for (size_t j = 0; j < qkv_dim; ++j) {
      if (j == 0 && attention_impl == AttentionImpl::kFlashTransposedQsBF16 &&
          kv_encoding == gcpp::KVEncoding::kBF16TwoTranspositions) {
        std::cerr << "att_out[0][" << j << "]=" << att_out.Row(i)[j]
                  << " gold=" << att_out_gold[i * qkv_dim + j] << "\n";
      }

      float diff_out =
          std::abs(att_out.Row(i)[j] - att_out_gold[i * qkv_dim + j]);
      if (diff_out >= tol) {
        if (failures < 5) {
          EXPECT_NEAR(att_out.Row(i)[j], att_out_gold[i * qkv_dim + j], tol)
              << "i=" << i << " j=" << j;
        }
        failures++;
      }
    }
  }
  if (failures > 5) {
    ADD_FAILURE() << "Truncated " << (failures - 5)
                  << " additional failures in RunTiledFlashAttentionTest.";
  }
}

void TestTiledFlashAttention() {
  RunTiledFlashAttentionTest<float>(gcpp::KVEncoding::kF32,
                                    AttentionImpl::kFlash, 1e-5f, 1e-3f, 5e-6f);
}

void TestTiledFlashAttentionBF16() {
  RunTiledFlashAttentionTest<BF16>(gcpp::KVEncoding::kBF16TwoTranspositions,
                                   AttentionImpl::kFlashTransposedQsBF16, 1e-3f,
                                   4e-2f, 1e-3f);
}

void TestTiledFlashAttentionInt8() {
  RunTiledFlashAttentionTest<int8_t>(
      gcpp::KVEncoding::kInt8, AttentionImpl::kFlash, 5e-3f, 2e-2f, 1e-3f);
}

void TestTiledFlashAttentionInt8BF16() {
  RunTiledFlashAttentionTest<int8_t>(gcpp::KVEncoding::kInt8TwoTranspositions,
                                     AttentionImpl::kFlashTransposedQsBF16,
                                     5e-3f, 2e-2f, 1e-3f);
}

void TestTiledFlashAttentionInt8Int16() {
  RunTiledFlashAttentionTest<int8_t>(gcpp::KVEncoding::kInt8TwoTranspositions,
                                     AttentionImpl::kFlashTransposedQsInt16,
                                     5e-3f, 2e-2f, 1e-3f);
}

void TestTiledFlashAttentionInt8VNNI() {
  RunTiledFlashAttentionTest<int8_t>(
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      AttentionImpl::kFlashTransposedQsInt8, 5e-3f, 2e-2f, 1e-3f);
}

void TestTiledFlashAttentionBF16MatrixAccumulation() {
  const hn::ScalableTag<hwy::bfloat16_t> dbf;
  if (hn::Lanes(dbf) > 32) {
    GTEST_SKIP() << "Skipping MatrixAccumulation test for target with register "
                    "size > 512-bit.";
    return;
  }

  const float tol = 2.0e-3f;
  const float tol_exp = 4e-2f;
  const float tol_max = 1e-3f;

  RunTiledFlashAttentionTest<BF16>(gcpp::KVEncoding::kBF16MatrixAccumulation,
                                   AttentionImpl::kFlashMatrixAccumulation, tol,
                                   tol_exp, tol_max, 0.0f);
}

void TestTiledFlashAttentionAMX() {
  if (!HaveAmxBf16()) return;
  const float tol = 2.0e-3f;
  const float tol_exp = 4e-2f;
  const float tol_max = 1e-3f;

  RunTiledFlashAttentionTest<BF16>(gcpp::KVEncoding::kBF16TwoTranspositions,
                                   AttentionImpl::kFlashAMX, tol, tol_exp,
                                   tol_max, 0.0f);
}

void TestTiledFlashAttentionAMXInt8() {
  if (!HaveAmxInt8()) return;
  RunTiledFlashAttentionTest<int8_t>(
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      AttentionImpl::kFlashAMXInt8, 5e-3f, 2e-2f, 1e-3f);
}

void TestTiledFlashAttentionInt8MatrixAccumulation() {
  const hn::ScalableTag<hwy::bfloat16_t> dbf;
  if (hn::Lanes(dbf) > 32) {
    GTEST_SKIP() << "Skipping MatrixAccumulation test for target with register "
                    "size > 512-bit.";
    return;
  }

  // INT8 has slightly larger error due to quantization, so we use slightly
  // larger tolerances
  const float tol = 1.5e-1f;
  const float tol_exp = 2e-1f;
  const float tol_max = 5e-2f;

  RunTiledFlashAttentionTest<int8_t>(gcpp::KVEncoding::kInt8MatrixAccumulation,
                                     AttentionImpl::kInt8MatrixAccumulation,
                                     tol, tol_exp, tol_max, 0.0f);
}

// Tile flash attention kernel under test, named by kernel family and query
// type. The first four are the generic kernels (no family prefix); the others
// are the matrix accumulation (ARM) and AMX kernels.
enum class TiledTestKernel {
  kF32,
  kBF16,
  kInt16,
  kInt8,
  kMatrixAccumulationBF16,
  kMatrixAccumulationInt8,
  kAmxBF16,
  kAmxInt8,
};

// Shared setup for the tile flash attention kernels: a Gaussian KV cache of
// `kSeqLen` tokens (more than two 256-token kernel blocks, with a partial last
// tile) in `kv_encoding`, `num_queries` Gaussian queries prepared for
// `kernel_type`, and per-query [start, last] ranges mixing full, late-start,
// early-end and short ranges within each kernel group.
template <typename KV_T>
struct TiledFlashAttentionTestSetup {
  static constexpr size_t kQkvDim = 64;
  static constexpr size_t kSeqLen = 600;
  using PosVec = std::vector<size_t, hwy::AlignedAllocator<size_t>>;

  TiledFlashAttentionTestSetup(gcpp::KVEncoding kv_encoding,
                               TiledTestKernel kernel_type, size_t num_queries,
                               ThreadingContext& ctx, size_t seq_len = kSeqLen)
      : kernel_type(kernel_type),
        num_queries(num_queries),
        kv("kv",
           Extents2D(
               hwy::DivCeil(seq_len, gcpp::KVCache::kTileSize),
               *gcpp::GetTileSizeBytes(kv_encoding, kQkvDim) / sizeof(KV_T)),
           ctx.allocator, MatPadding::kPacked),
        q_f32(PopulateTestQueries(num_queries, kQkvDim,
                                  TestDataDistribution::kGaussian)),
        q_bf16(num_queries * kQkvDim),
        q_i16(num_queries * kQkvDim),
        q_i8(num_queries * kQkvDim),
        q_scales(num_queries),
        q_ma_bf16(hwy::RoundUpTo(num_queries, 2) * kQkvDim),
        q_ma_i8(hwy::RoundUpTo(num_queries, 2) * kQkvDim),
        q_ma_scales(hwy::RoundUpTo(num_queries, 2)),
        start_pos(num_queries),
        last_pos(num_queries) {
    PopulateTestKVCache(kv, kv_encoding, kQkvDim,
                        TestDataDistribution::kGaussian);
    if (kernel_type == TiledTestKernel::kBF16 ||
        kernel_type == TiledTestKernel::kAmxBF16) {
      CompressQueriesBF16Contiguous(q_f32.data(), kQkvDim, num_queries,
                                    q_bf16.data());
    } else if (kernel_type == TiledTestKernel::kInt16) {
      CompressQueriesInt16Contiguous(q_f32.data(), kQkvDim, num_queries,
                                     q_i16.data(), q_scales.data());
    } else if (kernel_type == TiledTestKernel::kInt8) {
      CompressQueriesUint8Contiguous(q_f32.data(), kQkvDim, num_queries,
                                     q_i8.data(), q_scales.data());
    } else if (kernel_type == TiledTestKernel::kAmxInt8) {
      CompressQueriesInt8Contiguous(q_f32.data(), kQkvDim, num_queries,
                                    q_i8.data(), q_scales.data());
    } else if (kernel_type == TiledTestKernel::kMatrixAccumulationBF16) {
      CompressAndTransposeQueriesMatrixAccumulation(
          q_f32.data(), q_ma_bf16.data(), num_queries, kQkvDim);
    } else if (kernel_type == TiledTestKernel::kMatrixAccumulationInt8) {
      CompressAndQuantizeQueriesMatrixAccumulationInt8(
          q_f32.data(), q_ma_i8.data(), q_ma_scales.data(), num_queries,
          kQkvDim);
    }
    for (size_t i = 0; i < num_queries; ++i) {
      switch (i % 4) {
        case 0:  // Full range.
          start_pos[i] = 0;
          last_pos[i] = seq_len - 1;
          break;
        case 1:  // Late start: inactive in the first block.
          start_pos[i] = 300;
          last_pos[i] = seq_len - 1;
          break;
        case 2:  // Early end: inactive in the later blocks.
          start_pos[i] = 0;
          last_pos[i] = 200;
          break;
        default:  // Short range spanning a block boundary.
          start_pos[i] = 250;
          last_pos[i] = 270;
          break;
      }
    }
  }

  // Runs the kernel for `q_count` queries starting at `first_q`, with the
  // given per-query ranges, updating att_out, exp_sums and max_logits in place.
  // The matrix accumulation kernels pack queries in pairs, so they only support
  // running all queries at once. `kvs` defaults to the whole KV cache as one
  // matrix.
  void Run(size_t first_q, size_t q_count, hwy::Span<const size_t> starts,
           hwy::Span<const size_t> lasts, MatPtrT<float>& att_out,
           float* exp_sums, float* max_logits,
           hwy::AlignedVector<uint8_t>* workspace,
           hwy::Span<const MatPtr> kvs = {}) const {
    if (kvs.empty()) kvs = hwy::Span<const MatPtr>(&kv, 1);
    const hwy::Span<const float> scales(q_scales.data() + first_q, q_count);
    switch (kernel_type) {
      case TiledTestKernel::kF32:
        DispatchTileFlashAttentionReturnExpSumsAndMaxLogits(
            kvs, q_count, q_f32.data() + first_q * kQkvDim, starts, lasts,
            /*att_cap=*/0.0f, att_out, exp_sums, max_logits, workspace);
        break;
      case TiledTestKernel::kBF16:
        DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsBF16(
            kvs, q_count, q_bf16.data() + first_q * kQkvDim, starts, lasts,
            /*att_cap=*/0.0f, att_out, exp_sums, max_logits, workspace);
        break;
      case TiledTestKernel::kInt16:
        DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsInt16(
            kvs, q_count, q_i16.data() + first_q * kQkvDim, scales, starts,
            lasts, /*att_cap=*/0.0f, att_out, exp_sums, max_logits, workspace);
        break;
      case TiledTestKernel::kInt8:
        DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsInt8(
            kvs, q_count, q_i8.data() + first_q * kQkvDim, scales, starts,
            lasts, /*att_cap=*/0.0f, att_out, exp_sums, max_logits, workspace);
        break;
      case TiledTestKernel::kMatrixAccumulationBF16:
        HWY_ASSERT(first_q == 0 && q_count == num_queries);
        DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulation(
            kvs, q_count, q_ma_bf16.data(), starts, lasts, /*att_cap=*/0.0f,
            att_out, exp_sums, max_logits, workspace);
        break;
      case TiledTestKernel::kMatrixAccumulationInt8:
        HWY_ASSERT(first_q == 0 && q_count == num_queries);
        DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulationInt8(
            kvs, q_count, q_ma_i8.data(),
            hwy::Span<const float>(q_ma_scales.data(), q_count), starts, lasts,
            /*att_cap=*/0.0f, att_out, exp_sums, max_logits, workspace);
        break;
      case TiledTestKernel::kAmxBF16:
        DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsAMX(
            kvs, q_count, q_bf16.data() + first_q * kQkvDim, starts, lasts,
            /*att_cap=*/0.0f, att_out, exp_sums, max_logits);
        break;
      case TiledTestKernel::kAmxInt8:
        DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsAMXInt8(
            kvs, q_count, q_i8.data() + first_q * kQkvDim, scales, starts,
            lasts, /*att_cap=*/0.0f, att_out, exp_sums, max_logits, workspace);
        break;
    }
  }

  const TiledTestKernel kernel_type;
  const size_t num_queries;
  MatStorageT<KV_T> kv;
  AlignedFloatVector q_f32;
  std::vector<BF16, hwy::AlignedAllocator<BF16>> q_bf16;
  std::vector<int16_t, hwy::AlignedAllocator<int16_t>> q_i16;
  std::vector<int8_t, hwy::AlignedAllocator<int8_t>> q_i8;
  AlignedFloatVector q_scales;
  std::vector<BF16, hwy::AlignedAllocator<BF16>> q_ma_bf16;
  std::vector<int8_t, hwy::AlignedAllocator<int8_t>> q_ma_i8;
  AlignedFloatVector q_ma_scales;
  PosVec start_pos;
  PosVec last_pos;
};

// Queries in the same kernel group (4 or 8 queries) whose [start, last] ranges
// cover different kernel blocks: some start late, some end early. A query that
// is inactive in a block must not pick up stale step constants from the
// workspace, which is poisoned with 0xFF (NaN) here. The reference runs every
// query on its own, so no query is ever inactive while others are active.
template <typename KV_T>
void RunTiledFlashAttentionMixedRangesTest(gcpp::KVEncoding kv_encoding,
                                           TiledTestKernel kernel_type,
                                           const char* name, float tol) {
  using Setup = TiledFlashAttentionTestSetup<KV_T>;
  constexpr size_t kQkvDim = Setup::kQkvDim;
  constexpr size_t kNumQueries = 16;
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);
  const Setup setup(kv_encoding, kernel_type, kNumQueries, ctx);
  const auto& start_pos = setup.start_pos;
  const auto& last_pos = setup.last_pos;

  constexpr float kInitMax = -std::numeric_limits<float>::max() / 2.0f;
  const size_t padded_queries = hwy::RoundUpTo(kNumQueries, 16);

  // All queries in one call, with a NaN-poisoned workspace.
  MatStorageT<float> att_out("att_out", Extents2D(kNumQueries, kQkvDim),
                             ctx.allocator, MatPadding::kPacked);
  ZeroInit(att_out);  // att_out is IN/OUT and must start zeroed.
  std::vector<float> exp_sums(padded_queries, 0.0f);
  std::vector<float> max_logits(padded_queries, kInitMax);
  hwy::AlignedVector<uint8_t> poisoned_workspace(size_t{1} << 20, 0xFF);
  setup.Run(0, kNumQueries, hwy::Span<const size_t>(start_pos),
            hwy::Span<const size_t>(last_pos), att_out, exp_sums.data(),
            max_logits.data(), &poisoned_workspace);

  size_t num_failed_queries = 0;
  for (size_t i = 0; i < kNumQueries; ++i) {
    MatStorageT<float> ref_out("ref_out", Extents2D(1, kQkvDim), ctx.allocator,
                               MatPadding::kPacked);
    ZeroInit(ref_out);
    std::vector<float> ref_exp_sums(16, 0.0f);
    std::vector<float> ref_max_logits(16, kInitMax);
    hwy::AlignedVector<uint8_t> ref_workspace(size_t{1} << 20, 0);
    setup.Run(i, 1, hwy::Span<const size_t>(&start_pos[i], 1),
              hwy::Span<const size_t>(&last_pos[i], 1), ref_out,
              ref_exp_sums.data(), ref_max_logits.data(), &ref_workspace);

    // The single-query reference starts its block loop at its own start
    // position, so block boundaries (and hence rescaling and BF16/quantized
    // rounding of the step constants) differ from the grouped call; compare
    // with the same tolerances as the other tiled tests.
    float max_out_err = 0.0f;
    bool all_finite = true;
    for (size_t j = 0; j < kQkvDim; ++j) {
      const float out = att_out.Row(i)[j];
      all_finite &= std::isfinite(out);
      max_out_err = std::max(max_out_err, std::abs(out - ref_out.Row(0)[j]));
    }
    const float sum_err = std::abs(exp_sums[i] - ref_exp_sums[0]) /
                          std::max(1.0f, std::abs(ref_exp_sums[0]));
    const float max_err = std::abs(max_logits[i] - ref_max_logits[0]);
    if (!all_finite || !(max_out_err <= tol) || !(sum_err <= tol) ||
        !(max_err <= tol)) {
      ++num_failed_queries;
      ADD_FAILURE() << name << " q=" << i << " [" << start_pos[i] << ","
                    << last_pos[i] << "] finite=" << all_finite
                    << " max_att_out_err=" << max_out_err
                    << " rel_exp_sum_err=" << sum_err
                    << " max_logit_err=" << max_err << " tol=" << tol;
    }
  }
  EXPECT_EQ(num_failed_queries, size_t{0}) << name;
}

void TestTiledFlashAttentionMixedQueryRanges() {
  RunTiledFlashAttentionMixedRangesTest<float>(
      gcpp::KVEncoding::kF32, TiledTestKernel::kF32, "F32kv_F32q", 1e-4f);
  RunTiledFlashAttentionMixedRangesTest<BF16>(
      gcpp::KVEncoding::kBF16TwoTranspositions, TiledTestKernel::kBF16,
      "BF16TTkv_BF16q", 1e-3f);
  RunTiledFlashAttentionMixedRangesTest<int8_t>(
      gcpp::KVEncoding::kInt8, TiledTestKernel::kF32, "Int8kv_F32q",
      5e-3f);
  RunTiledFlashAttentionMixedRangesTest<int8_t>(
      gcpp::KVEncoding::kInt8TwoTranspositions, TiledTestKernel::kBF16,
      "Int8TTkv_BF16q", 5e-3f);
  RunTiledFlashAttentionMixedRangesTest<int8_t>(
      gcpp::KVEncoding::kInt8TwoTranspositions, TiledTestKernel::kInt16,
      "Int8TTkv_Int16q", 5e-3f);
  RunTiledFlashAttentionMixedRangesTest<int8_t>(
      gcpp::KVEncoding::kInt8VNNITwoTranspositions, TiledTestKernel::kInt8,
      "Int8VNNIkv_Uint8q", 5e-3f);
}

// Kernel-agnostic check that tile flash attention kernels can be chained over
// the KV range: running `kernel` once over each query's full
// [starts[i], lasts[i]] range must match `num_chunks` consecutive calls over
// sub-ranges that carry att_out, exp_sums and max_logits between calls.
//
// `kernel(starts, lasts, att_out, exp_sums, max_logits, workspace)` must run
// all `num_queries` queries and update att_out (IN/OUT), exp_sums and
// max_logits in place. Each query is split at its own fractional points, so
// chunk boundaries differ across queries and do not align with kernel blocks.
// The chained calls use a fresh 0xFF-poisoned (NaN) workspace per call, so no
// state may be kept in the workspace, and a padded (kOdd) att_out, so att_out
// must be addressed via its stride.
template <class KernelFn>
void CheckChainedCallsMatchSingleCall(const KernelFn& kernel,
                                      ThreadingContext& ctx,
                                      size_t num_queries, size_t qkv_dim,
                                      hwy::Span<const size_t> starts,
                                      hwy::Span<const size_t> lasts,
                                      size_t num_chunks, const char* name,
                                      float tol) {
  using PosVec = std::vector<size_t, hwy::AlignedAllocator<size_t>>;
  constexpr float kInitMax = -std::numeric_limits<float>::max() / 2.0f;
  constexpr size_t kWorkspaceBytes = size_t{1} << 20;
  const size_t padded_queries = hwy::RoundUpTo(num_queries, 16);

  // Single call over the full ranges.
  MatStorageT<float> single_out("single_out", Extents2D(num_queries, qkv_dim),
                                ctx.allocator, MatPadding::kPacked);
  ZeroInit(single_out);
  std::vector<float> single_sums(padded_queries, 0.0f);
  std::vector<float> single_max(padded_queries, kInitMax);
  hwy::AlignedVector<uint8_t> workspace(kWorkspaceBytes, 0);
  kernel(starts, lasts, single_out, single_sums.data(), single_max.data(),
         &workspace);

  // Chained calls over consecutive sub-ranges.
  MatStorageT<float> chained_out("chained_out",
                                 Extents2D(num_queries, qkv_dim),
                                 ctx.allocator, MatPadding::kOdd);
  ZeroInit(chained_out);
  std::vector<float> chained_sums(padded_queries, 0.0f);
  std::vector<float> chained_max(padded_queries, kInitMax);
  PosVec chunk_starts(num_queries);
  PosVec chunk_lasts(num_queries);
  for (size_t c = 0; c < num_chunks; ++c) {
    for (size_t i = 0; i < num_queries; ++i) {
      const size_t len = lasts[i] - starts[i] + 1;
      // Every chunk must be non-empty for every query: the [start, last] API
      // cannot express an empty range.
      HWY_ASSERT(len >= num_chunks);
      chunk_starts[i] = starts[i] + len * c / num_chunks;
      chunk_lasts[i] = starts[i] + len * (c + 1) / num_chunks - 1;
    }
    hwy::AlignedVector<uint8_t> poisoned_workspace(kWorkspaceBytes, 0xFF);
    kernel(hwy::Span<const size_t>(chunk_starts),
           hwy::Span<const size_t>(chunk_lasts), chained_out,
           chained_sums.data(), chained_max.data(), &poisoned_workspace);
  }

  // Block boundaries (and hence rescaling and BF16/quantized rounding of the
  // step constants) differ between the single and chained calls, so compare
  // with tolerances.
  size_t num_failed_queries = 0;
  for (size_t i = 0; i < num_queries; ++i) {
    float max_out_err = 0.0f;
    bool all_finite = true;
    for (size_t j = 0; j < qkv_dim; ++j) {
      const float out = chained_out.Row(i)[j];
      all_finite &= std::isfinite(out);
      max_out_err =
          std::max(max_out_err, std::abs(out - single_out.Row(i)[j]));
    }
    const float sum_err = std::abs(chained_sums[i] - single_sums[i]) /
                          std::max(1.0f, std::abs(single_sums[i]));
    const float max_err = std::abs(chained_max[i] - single_max[i]);
    if (!all_finite || !(max_out_err <= tol) || !(sum_err <= tol) ||
        !(max_err <= tol)) {
      ++num_failed_queries;
      ADD_FAILURE() << name << " chunks=" << num_chunks << " q=" << i << " ["
                    << starts[i] << "," << lasts[i] << "] finite=" << all_finite
                    << " max_att_out_err=" << max_out_err
                    << " rel_exp_sum_err=" << sum_err
                    << " max_logit_err=" << max_err << " tol=" << tol;
    }
  }
  EXPECT_EQ(num_failed_queries, size_t{0}) << name << " chunks=" << num_chunks;
}

// Runs CheckChainedCallsMatchSingleCall on `kernel_type` for each of
// `query_counts`. The default 15 queries also exercise the remainder query
// groups, which write directly into the unpadded att_out rows.
template <typename KV_T>
void RunTiledFlashAttentionChainingTest(
    gcpp::KVEncoding kv_encoding, TiledTestKernel kernel_type,
    const char* name, float tol,
    std::initializer_list<size_t> query_counts = {16, 15}) {
  using Setup = TiledFlashAttentionTestSetup<KV_T>;
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);
  for (size_t num_queries : query_counts) {
    const Setup setup(kv_encoding, kernel_type, num_queries, ctx);
    auto kernel = [&](hwy::Span<const size_t> starts,
                      hwy::Span<const size_t> lasts, MatPtrT<float>& att_out,
                      float* exp_sums, float* max_logits,
                      hwy::AlignedVector<uint8_t>* workspace) {
      setup.Run(0, num_queries, starts, lasts, att_out, exp_sums, max_logits,
                workspace);
    };
    for (size_t num_chunks : {size_t{2}, size_t{3}}) {
      CheckChainedCallsMatchSingleCall(
          kernel, ctx, num_queries, Setup::kQkvDim,
          hwy::Span<const size_t>(setup.start_pos),
          hwy::Span<const size_t>(setup.last_pos), num_chunks, name, tol);
    }
  }
}

void TestTiledFlashAttentionChainedCalls() {
  RunTiledFlashAttentionChainingTest<float>(
      gcpp::KVEncoding::kF32, TiledTestKernel::kF32, "F32kv_F32q", 1e-4f);
  // BF16 step constants are normalized by a different partial sum in each
  // chained call, so their rounding differs from the single call; short
  // ranges do not average this out, hence the looser tolerance.
  RunTiledFlashAttentionChainingTest<BF16>(
      gcpp::KVEncoding::kBF16TwoTranspositions, TiledTestKernel::kBF16,
      "BF16TTkv_BF16q", 5e-3f);
  RunTiledFlashAttentionChainingTest<int8_t>(
      gcpp::KVEncoding::kInt8, TiledTestKernel::kF32, "Int8kv_F32q",
      5e-3f);
  RunTiledFlashAttentionChainingTest<int8_t>(
      gcpp::KVEncoding::kInt8TwoTranspositions, TiledTestKernel::kBF16,
      "Int8TTkv_BF16q", 5e-3f);
  RunTiledFlashAttentionChainingTest<int8_t>(
      gcpp::KVEncoding::kInt8TwoTranspositions, TiledTestKernel::kInt16,
      "Int8TTkv_Int16q", 5e-3f);
  RunTiledFlashAttentionChainingTest<int8_t>(
      gcpp::KVEncoding::kInt8VNNITwoTranspositions, TiledTestKernel::kInt8,
      "Int8VNNIkv_Uint8q", 5e-3f);
}

void TestTiledFlashAttentionMatrixAccumulationChainedCalls() {
  const hn::ScalableTag<hwy::bfloat16_t> dbf;
  if (hn::Lanes(dbf) > 32) {
    GTEST_SKIP() << "Skipping MatrixAccumulation test for target with register "
                    "size > 512-bit.";
    return;
  }
  // Both kernels round the softmax probabilities P to BF16 (or quantize them to
  // int8 with a per-block scale) after normalizing by the running sum, which
  // differs between the single and chained calls. The measured max absolute
  // att_out difference is ~3e-3 for both kernels, on the 21-token queries
  // (outputs ~0.3); longer ranges stay below ~2.7e-3. 5e-3 leaves ~1.7x
  // headroom, the same as the generic BF16 kernel.
  RunTiledFlashAttentionChainingTest<BF16>(
      gcpp::KVEncoding::kBF16MatrixAccumulation,
      TiledTestKernel::kMatrixAccumulationBF16, "BF16MAkv_BF16q", 5e-3f);
  RunTiledFlashAttentionChainingTest<int8_t>(
      gcpp::KVEncoding::kInt8MatrixAccumulation,
      TiledTestKernel::kMatrixAccumulationInt8, "Int8MAkv_Int8q", 5e-3f);
}

// The KV cache may be passed as several chunks whose rows (tiles) together form
// the token sequence. Splitting the cache at tile boundaries that do not align
// with kernel blocks must give bitwise the same result as one chunk, for both
// tile-aligned and mid-tile [start, last] ranges.
template <typename KV_T>
void RunTiledFlashAttentionSplitKVTest(gcpp::KVEncoding kv_encoding,
                                       TiledTestKernel kernel_type,
                                       const char* name, float chain_tol) {
  using Setup = TiledFlashAttentionTestSetup<KV_T>;
  constexpr size_t kQkvDim = Setup::kQkvDim;
  // Spans many kernel blocks (64 to 512 tokens, depending on kernel and
  // target), so tile gathering continues across blocks and chunks.
  constexpr size_t kLongSeqLen = 1500;
  constexpr float kInitMax = -std::numeric_limits<float>::max() / 2.0f;
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);
  for (size_t num_queries : {size_t{16}, size_t{15}}) {
    const Setup setup(kv_encoding, kernel_type, num_queries, ctx, kLongSeqLen);
    const size_t num_tiles = setup.kv.Rows();
    const size_t padded_queries = hwy::RoundUpTo(num_queries, 16);

    // Mid-tile start (50 % 32 == 18): in the generic kernel, every block then
    // shares its first tile with the last tile of the previous block.
    typename Setup::PosVec mid_tile_starts = setup.start_pos;
    for (size_t& s : mid_tile_starts) {
      s = std::max(s, size_t{50});
    }

    // Cross-check the single call against 3 chained calls over sub-ranges, to
    // catch an off-by-one in per-block tile gathering that would affect
    // single-chunk and split-KV runs identically.
    auto single_chunk_kernel =
        [&](hwy::Span<const size_t> starts, hwy::Span<const size_t> lasts,
            MatPtrT<float>& att_out, float* exp_sums, float* max_logits,
            hwy::AlignedVector<uint8_t>* workspace) {
          setup.Run(0, num_queries, starts, lasts, att_out, exp_sums,
                    max_logits, workspace);
        };
    CheckChainedCallsMatchSingleCall(single_chunk_kernel, ctx, num_queries,
                                     kQkvDim,
                                     hwy::Span<const size_t>(mid_tile_starts),
                                     hwy::Span<const size_t>(setup.last_pos),
                                     /*num_chunks=*/3, name, chain_tol);

    // Uneven splits, and one chunk per tile.
    std::vector<std::vector<size_t>> splits = {{3, 1, 7}, {}};
    splits.back().assign(num_tiles, 1);
    for (const auto& starts : {setup.start_pos, mid_tile_starts}) {
      auto run = [&](hwy::Span<const MatPtr> kvs, MatPtrT<float>& att_out,
                     std::vector<float>& exp_sums,
                     std::vector<float>& max_logits) {
        ZeroInit(att_out);
        exp_sums.assign(padded_queries, 0.0f);
        max_logits.assign(padded_queries, kInitMax);
        hwy::AlignedVector<uint8_t> workspace(size_t{1} << 20, 0xFF);
        setup.Run(0, num_queries, hwy::Span<const size_t>(starts),
                  hwy::Span<const size_t>(setup.last_pos), att_out,
                  exp_sums.data(), max_logits.data(), &workspace, kvs);
      };

      MatStorageT<float> ref_out("ref_out", Extents2D(num_queries, kQkvDim),
                                 ctx.allocator, MatPadding::kPacked);
      std::vector<float> ref_exp_sums, ref_max_logits;
      run(hwy::Span<const MatPtr>(&setup.kv, 1), ref_out, ref_exp_sums,
          ref_max_logits);

      for (const std::vector<size_t>& split : splits) {
        std::vector<MatPtr> kvs;
        size_t first = 0;
        for (size_t i = 0; first < num_tiles; ++i) {
          const size_t rows = HWY_MIN(i < split.size() ? split[i] : num_tiles,
                                      num_tiles - first);
          MatPtr view = setup.kv;
          view.OverrideRows(rows);
          view.SetPtr(const_cast<uint8_t*>(setup.kv.RowBytes(first)),
                      setup.kv.Stride());
          kvs.push_back(view);
          first += rows;
        }

        MatStorageT<float> out("out", Extents2D(num_queries, kQkvDim),
                               ctx.allocator, MatPadding::kPacked);
        std::vector<float> exp_sums, max_logits;
        run(hwy::Span<const MatPtr>(kvs.data(), kvs.size()), out, exp_sums,
            max_logits);
        for (size_t q = 0; q < num_queries; ++q) {
          EXPECT_EQ(exp_sums[q], ref_exp_sums[q])
              << name << " chunks=" << kvs.size() << " q=" << q;
          EXPECT_EQ(max_logits[q], ref_max_logits[q])
              << name << " chunks=" << kvs.size() << " q=" << q;
          for (size_t d = 0; d < kQkvDim; ++d) {
            ASSERT_EQ(out.Row(q)[d], ref_out.Row(q)[d])
                << name << " chunks=" << kvs.size() << " q=" << q << " d=" << d;
          }
        }
      }
    }
  }
}

void TestTiledFlashAttentionSplitKV() {
  RunTiledFlashAttentionSplitKVTest<float>(
      gcpp::KVEncoding::kF32, TiledTestKernel::kF32, "F32kv_F32q", 1e-4f);
  RunTiledFlashAttentionSplitKVTest<BF16>(
      gcpp::KVEncoding::kBF16TwoTranspositions, TiledTestKernel::kBF16,
      "BF16TTkv_BF16q", 5e-3f);
  RunTiledFlashAttentionSplitKVTest<int8_t>(
      gcpp::KVEncoding::kInt8TwoTranspositions, TiledTestKernel::kInt16,
      "Int8TTkv_Int16q", 5e-3f);
  RunTiledFlashAttentionSplitKVTest<int8_t>(
      gcpp::KVEncoding::kInt8VNNITwoTranspositions, TiledTestKernel::kInt8,
      "Int8VNNIkv_Uint8q", 5e-3f);
  const hn::ScalableTag<hwy::bfloat16_t> dbf;
  if (hn::Lanes(dbf) <= 32) {
    RunTiledFlashAttentionSplitKVTest<BF16>(
        gcpp::KVEncoding::kBF16MatrixAccumulation,
        TiledTestKernel::kMatrixAccumulationBF16, "BF16MAkv_BF16q", 5e-3f);
    RunTiledFlashAttentionSplitKVTest<int8_t>(
        gcpp::KVEncoding::kInt8MatrixAccumulation,
        TiledTestKernel::kMatrixAccumulationInt8, "Int8MAkv_Int8q", 5e-3f);
  }
}

// AMX kernels process 32-query blocks: 64 queries are two full blocks, 40 are a
// full block plus a partial one, and 15 are a single partial block.
void TestTiledFlashAttentionAMXChainedCalls() {
  // Skip visibly rather than silently passing on hosts without AMX.
  if (!HaveAmxBf16() && !HaveAmxInt8()) {
    GTEST_SKIP() << "AMX is not available on this host.";
  }
  if (HaveAmxBf16()) {
    RunTiledFlashAttentionChainingTest<BF16>(
        gcpp::KVEncoding::kBF16TwoTranspositions, TiledTestKernel::kAmxBF16,
        "BF16TTkv_BF16q_AMX", 5e-3f, {64, 40, 15});
  }
  if (HaveAmxInt8()) {
    RunTiledFlashAttentionChainingTest<int8_t>(
        gcpp::KVEncoding::kInt8VNNITwoTranspositions,
        TiledTestKernel::kAmxInt8, "Int8VNNIkv_Int8q_AMX", 5e-3f,
        {64, 40, 15});
  }
}

template <typename KV_T>
void RunTiledFlashAttentionDifferentialTest(
    size_t kv_seq_len, float tol, float tol_exp, float tol_max,
    gcpp::KVEncoding ref_encoding, gcpp::KVEncoding opt_encoding,
    AttentionImpl opt_impl, const char* type_name, size_t num_queries = 37,
    size_t qkv_dim = 64,
    TestDataDistribution dist = TestDataDistribution::kPositiveRamp) {
  const hn::ScalableTag<hwy::bfloat16_t> dbf;
  if (hn::Lanes(dbf) > 32) {
    GTEST_SKIP() << "Skipping MatrixAccumulation test for target with register "
                    "size > 512-bit.";
    return;
  }

  size_t padded_kv_seq_len =
      hwy::RoundUpTo(kv_seq_len, gcpp::KVCache::kTileSize);
  float att_cap = 0.0f;
  size_t num_queries_per_timestep = 1;
  size_t num_tokens = num_queries / num_queries_per_timestep;
  size_t kv_seq_end =
      kv_seq_len - hwy::DivCeil(num_queries, num_queries_per_timestep);
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);

  // Set up reference cache
  size_t ref_tile_size_bytes = *gcpp::GetTileSizeBytes(ref_encoding, qkv_dim);
  size_t ref_tile_size_in_elements = ref_tile_size_bytes / sizeof(KV_T);
  MatStorageT<KV_T> kv_ref(
      "kv_ref",
      Extents2D(padded_kv_seq_len / gcpp::KVCache::kTileSize,
                ref_tile_size_in_elements),
      ctx.allocator, MatPadding::kPacked);
  PopulateTestKVCache(kv_ref, ref_encoding, qkv_dim, dist);

  AlignedFloatVector q_all_ref =
      PopulateTestQueries(num_queries, qkv_dim, dist);
  std::vector<BF16, hwy::AlignedAllocator<BF16>> bf16_queries_ref(num_queries *
                                                                  qkv_dim);
  CompressQueriesBF16Contiguous(q_all_ref.data(), qkv_dim, num_queries,
                                bf16_queries_ref.data());

  MatStorageT<float> att_out_ref("att_out_ref", Extents2D(num_queries, qkv_dim),
                                 ctx.allocator, MatPadding::kPacked);

  HWY_LANES_CONSTEXPR size_t lanes = 4;
  size_t num_queries_rounded_to_lanes = hwy::RoundUpTo(num_queries, lanes);
  std::vector<float> exp_denominator_sums_ref(num_queries_rounded_to_lanes);
  std::vector<float> max_logits_ref(num_queries_rounded_to_lanes);
  for (size_t i = 0; i < num_queries; ++i) {
    hwy::ZeroBytes(att_out_ref.Row(i),
                   qkv_dim * sizeof(decltype(att_out_ref.Row(i)[0])));
    exp_denominator_sums_ref[i] = 0.0f;
    max_logits_ref[i] = -std::numeric_limits<float>::max() / 2.0f;
  }

  // Set up Optimized cache (Matrix Accumulation)
  size_t opt_tile_size_bytes = *gcpp::GetTileSizeBytes(opt_encoding, qkv_dim);
  size_t opt_tile_size_in_elements = opt_tile_size_bytes / sizeof(KV_T);
  MatStorageT<KV_T> kv("kv",
                       Extents2D(padded_kv_seq_len / gcpp::KVCache::kTileSize,
                                 opt_tile_size_in_elements),
                       ctx.allocator, MatPadding::kPacked);
  PopulateTestKVCache(kv, opt_encoding, qkv_dim, dist);

  AlignedFloatVector q_all = PopulateTestQueries(num_queries, qkv_dim, dist);

  hwy::AlignedVector<int8_t> int8_queries;
  std::vector<BF16, hwy::AlignedAllocator<BF16>> bf16_queries;
  hwy::AlignedVector<float> q_scales;

  size_t num_queries_rounded = hwy::RoundUpTo(num_queries, 2);

  if (opt_impl == AttentionImpl::kInt8MatrixAccumulation) {
    int8_queries.resize(num_queries_rounded * qkv_dim);
    q_scales.resize(num_queries_rounded);
    CompressAndQuantizeQueriesMatrixAccumulationInt8(
        q_all.data(), int8_queries.data(), q_scales.data(), num_queries,
        qkv_dim);
  } else if (opt_impl == AttentionImpl::kFlashAMX) {
    bf16_queries.resize(num_queries * qkv_dim);
    CompressQueriesBF16Contiguous(q_all.data(), qkv_dim, num_queries,
                                  bf16_queries.data());
  } else if (opt_impl == AttentionImpl::kFlashAMXInt8) {
    int8_queries.resize(num_queries * qkv_dim);
    q_scales.resize(num_queries);
    CompressQueriesInt8Contiguous(q_all.data(), qkv_dim, num_queries,
                                  int8_queries.data(), q_scales.data());
  } else {
    bf16_queries.resize(num_queries_rounded * qkv_dim);
    CompressAndTransposeQueriesMatrixAccumulation(
        q_all.data(), bf16_queries.data(), num_queries, qkv_dim);
  }

  MatStorageT<float> att_out("att_out", Extents2D(num_queries, qkv_dim),
                             ctx.allocator, MatPadding::kPacked);

  std::vector<float> exp_denominator_sums(num_queries_rounded_to_lanes);
  std::vector<float> max_logits(num_queries_rounded_to_lanes);
  for (size_t i = 0; i < num_queries; ++i) {
    hwy::ZeroBytes(att_out.Row(i),
                   qkv_dim * sizeof(decltype(att_out.Row(i)[0])));
    exp_denominator_sums[i] = 0.0f;
    max_logits[i] = -std::numeric_limits<float>::max() / 2.0f;
  }

  std::vector<size_t, hwy::AlignedAllocator<size_t>> start_pos_per_query;
  std::vector<size_t, hwy::AlignedAllocator<size_t>> last_pos_per_query;
  start_pos_per_query.reserve(num_queries);
  last_pos_per_query.reserve(num_queries);
  for (size_t token_idx = 0; token_idx < num_tokens; ++token_idx) {
    ssize_t query_last_pos = kv_seq_end + token_idx;
    ssize_t query_start_pos =
        std::max(query_last_pos - 100000 + 1, static_cast<ssize_t>(0));
    for (size_t q_head_idx = 0; q_head_idx < num_queries_per_timestep;
         ++q_head_idx) {
      start_pos_per_query.push_back(query_start_pos);
      last_pos_per_query.push_back(query_last_pos);
    }
  }

  // Run reference
  hwy::Span<const MatPtr> kvs_ref(&kv_ref, 1);
  if (ref_encoding == gcpp::KVEncoding::kInt8VNNITwoTranspositions) {
    std::vector<int8_t, hwy::AlignedAllocator<int8_t>> int8_queries_ref(
        num_queries * qkv_dim);
    AlignedFloatVector q_scales_ref(num_queries);
    CompressQueriesUint8Contiguous(q_all_ref.data(), qkv_dim, num_queries,
                                   int8_queries_ref.data(),
                                   q_scales_ref.data());
    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsInt8(
        kvs_ref, num_queries, int8_queries_ref.data(), q_scales_ref,
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out_ref,
        exp_denominator_sums_ref.data(), max_logits_ref.data(),
        /*worker_workspace=*/nullptr);
  } else {
    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsBF16(
        kvs_ref, num_queries, bf16_queries_ref.data(),
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out_ref,
        exp_denominator_sums_ref.data(), max_logits_ref.data(),
        /*worker_workspace=*/nullptr);
  }

  // Run optimized
  hwy::Span<const MatPtr> kvs(&kv, 1);
  if (opt_impl == AttentionImpl::kInt8MatrixAccumulation) {
    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulationInt8(
        kvs, num_queries, int8_queries.data(), q_scales,
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  } else if (opt_impl == AttentionImpl::kFlashAMX) {
    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsAMX(
        kvs, num_queries, bf16_queries.data(),
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data());
  } else if (opt_impl == AttentionImpl::kFlashAMXInt8) {
    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsAMXInt8(
        kvs, num_queries, int8_queries.data(), q_scales,
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  } else {
    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulation(
        kvs, num_queries, bf16_queries.data(),
        hwy::Span<const size_t>(start_pos_per_query),
        hwy::Span<const size_t>(last_pos_per_query), att_cap, att_out,
        exp_denominator_sums.data(), max_logits.data(),
        /*worker_workspace=*/nullptr);
  }

  // Verification
  float max_abs_err = 0.0f;
  float max_exp_err = 0.0f;
  float max_logit_err = 0.0f;
  float max_abs_ref = 0.0f;
  float mse_sum = 0.0f;
  float dot_prod = 0.0f;
  float norm_ref = 0.0f;
  float norm_out = 0.0f;

  size_t failures = 0;
  for (size_t i = 0; i < num_queries; ++i) {
    float diff_exp =
        std::abs(exp_denominator_sums[i] - exp_denominator_sums_ref[i]);
    max_exp_err = std::max(max_exp_err, diff_exp);
    if (diff_exp >= tol_exp) {
      if (failures < 5) {
        EXPECT_NEAR(exp_denominator_sums[i], exp_denominator_sums_ref[i],
                    tol_exp)
            << "i=" << i << " (Type: " << type_name
            << ", SeqLen: " << kv_seq_len << ")";
      }
      failures++;
    }

    float diff_max = std::abs(max_logits[i] - max_logits_ref[i]);
    max_logit_err = std::max(max_logit_err, diff_max);
    if (diff_max >= tol_max) {
      if (failures < 5) {
        EXPECT_NEAR(max_logits[i], max_logits_ref[i], tol_max)
            << "i=" << i << " (Type: " << type_name
            << ", SeqLen: " << kv_seq_len << ")";
      }
      failures++;
    }

    for (size_t j = 0; j < qkv_dim; ++j) {
      float v_ref = att_out_ref.Row(i)[j];
      float v_out = att_out.Row(i)[j];
      float diff = std::abs(v_ref - v_out);
      max_abs_err = std::max(max_abs_err, diff);
      max_abs_ref = std::max(max_abs_ref, std::abs(v_ref));
      mse_sum += diff * diff;
      dot_prod += v_ref * v_out;
      norm_ref += v_ref * v_ref;
      norm_out += v_out * v_out;
      if (diff >= tol) {
        if (failures < 5) {
          EXPECT_NEAR(v_out, v_ref, tol)
              << "i=" << i << " j=" << j << " (Type: " << type_name
              << ", SeqLen: " << kv_seq_len << ")";
        }
        failures++;
      }
    }
  }
  float cosine_sim = dot_prod / (std::sqrt(norm_ref) * std::sqrt(norm_out));
  float mse = mse_sum / (num_queries * qkv_dim);
  std::cerr << "=== Numerical Verification Results (" << type_name
            << ", SeqLen: " << kv_seq_len << ") ===\n"
            << "  Cosine Similarity:  " << cosine_sim << "\n"
            << "  Max Absolute Error: " << max_abs_err << "\n"
            << "  Mean Squared Error: " << mse << "\n"
            << "  Max |Reference|:    " << max_abs_ref << "\n"
            << "  Max Exp Sum Error:  " << max_exp_err << "\n"
            << "  Max Logit Error:    " << max_logit_err << "\n"
            << "  Failures:           " << failures << "\n";
}

void TestTiledFlashAttentionBF16MatrixAccumulationLargeVerification() {
  RunTiledFlashAttentionDifferentialTest<BF16>(
      2048, 1.0e-1f, 1.1e-1f, 1e-4f, gcpp::KVEncoding::kBF16TwoTranspositions,
      gcpp::KVEncoding::kBF16MatrixAccumulation,
      AttentionImpl::kFlashMatrixAccumulation, "BF16");
}

void TestTiledFlashAttentionInt8MatrixAccumulationLargeVerification() {
  RunTiledFlashAttentionDifferentialTest<int8_t>(
      1024, 1.5e-1f, 5.0, 8.0e-2f, gcpp::KVEncoding::kInt8TwoTranspositions,
      gcpp::KVEncoding::kInt8MatrixAccumulation,
      AttentionImpl::kInt8MatrixAccumulation, "Int8");
}

void TestTiledFlashAttentionAMXLargeVerification() {
  if (!HaveAmxBf16()) return;
  RunTiledFlashAttentionDifferentialTest<BF16>(
      2048, 1.0e-1f, 1.1e-1f, 1e-4f, gcpp::KVEncoding::kBF16TwoTranspositions,
      gcpp::KVEncoding::kBF16TwoTranspositions, AttentionImpl::kFlashAMX,
      "AMX_BF16");
}

void TestTiledFlashAttentionAMXInt8LargeVerification() {
  if (!HaveAmxInt8()) return;
  RunTiledFlashAttentionDifferentialTest<int8_t>(
      2048, 3.0e-2f, 5.0e-2f, 1.0e-3f,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      AttentionImpl::kFlashAMXInt8, "AMX_Int8");
  RunTiledFlashAttentionDifferentialTest<int8_t>(
      2048, 1.0e-1f, 5.0e-2f, 1.0e-3f,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      AttentionImpl::kFlashAMXInt8, "AMX_Int8_Dim256", /*num_queries=*/68,
      /*qkv_dim=*/256);
  RunTiledFlashAttentionDifferentialTest<int8_t>(
      2048, 5.0e-3f, 1.0e-3f, 1.0e-4f,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      AttentionImpl::kFlashAMXInt8, "AMX_Int8_Gaussian", /*num_queries=*/37,
      /*qkv_dim=*/64, TestDataDistribution::kGaussian);
  RunTiledFlashAttentionDifferentialTest<int8_t>(
      2048, 2.0e-1f, 1.0e-3f, 1.0e-4f,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      AttentionImpl::kFlashAMXInt8, "AMX_Int8_GaussianOutliers",
      /*num_queries=*/37, /*qkv_dim=*/64,
      TestDataDistribution::kGaussianWithOutliers);
}

void TestTiledFlashAttentionAMXInt8Fallback() {
  // Only meaningful when AMX-INT8 is unavailable (exercises the VNNI fallback).
#if GEMMA_HAVE_AMX_INT8
  if (hwy::HaveTile64BMatMulI8()) return;
#endif
  RunTiledFlashAttentionDifferentialTest<int8_t>(
      2048, 1e-5f, 1e-5f, 1e-5f, gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      gcpp::KVEncoding::kInt8VNNITwoTranspositions,
      AttentionImpl::kFlashAMXInt8, "AMX_Int8_Fallback", /*num_queries=*/37,
      /*qkv_dim=*/64, TestDataDistribution::kGaussianWithOutliers);
}

// Sets the process-wide options during its lifetime.
class ScopedArmInt8FlashAttentionOpts {
 public:
  explicit ScopedArmInt8FlashAttentionOpts(
      const ArmInt8FlashAttentionOpts& opts)
      : prev_(GetArmInt8FlashAttentionOpts()) {
    SetArmInt8FlashAttentionOpts(opts);
  }
  ScopedArmInt8FlashAttentionOpts(const ScopedArmInt8FlashAttentionOpts&) =
      delete;
  ScopedArmInt8FlashAttentionOpts& operator=(
      const ScopedArmInt8FlashAttentionOpts&) = delete;
  ~ScopedArmInt8FlashAttentionOpts() { SetArmInt8FlashAttentionOpts(prev_); }

 private:
  const ArmInt8FlashAttentionOpts prev_;
};

// Inputs for running the int8 matrix accumulation kernel with different
// `ArmInt8FlashAttentionOpts`, also on targets where they are off by default.
struct ArmInt8OptsTestSetup {
  struct Result {
    MatStorageT<float> att_out;
    std::vector<float> exp_sums;
    std::vector<float> max_logits;
  };

  // The KV cache is split into chunks of `chunk_tiles` tiles, followed by one
  // with the remaining tiles.
  ArmInt8OptsTestSetup(
      size_t num_queries, size_t qkv_dim, size_t seq_len,
      std::vector<size_t> chunk_tiles = {},
      TestDataDistribution dist = TestDataDistribution::kGaussian,
      MatPadding kv_padding = MatPadding::kPacked)
      : num_queries(num_queries),
        qkv_dim(qkv_dim),
        seq_len(seq_len),
        q_i8(hwy::RoundUpTo(num_queries, 2) * qkv_dim),
        q_scales(hwy::RoundUpTo(num_queries, 2)),
        start_pos(num_queries, 0),
        last_pos(num_queries, seq_len - 1) {
    const gcpp::KVEncoding encoding = gcpp::KVEncoding::kInt8MatrixAccumulation;
    size_t remaining = hwy::DivCeil(seq_len, gcpp::KVCache::kTileSize);
    for (size_t num_tiles : chunk_tiles) remaining -= num_tiles;
    chunk_tiles.push_back(remaining);
    for (size_t num_tiles : chunk_tiles) {
      kv.emplace_back(
          "kv",
          Extents2D(num_tiles, *gcpp::GetTileSizeBytes(encoding, qkv_dim)),
          ctx.allocator, kv_padding);
      PopulateTestKVCache(kv.back(), encoding, qkv_dim, dist);
    }
    const AlignedFloatVector q_f32 =
        PopulateTestQueries(num_queries, qkv_dim, dist);
    CompressAndQuantizeQueriesMatrixAccumulationInt8(
        q_f32.data(), q_i8.data(), q_scales.data(), num_queries, qkv_dim);
  }

  // Ranges which start or end in different 512-token blocks, so that both, one
  // or none of the queries in a pair are active.
  void SetMixedRanges() {
    const size_t end = seq_len - 1;
    const size_t ranges[5][2] = {
        {0, end}, {540, end}, {0, 480}, {500, 530}, {1024, end}};
    for (size_t i = 0; i < num_queries; ++i) {
      start_pos[i] = ranges[i % 5][0];
      last_pos[i] = ranges[i % 5][1];
    }
  }

  // Sets the K (`index` = 0) or V (`index` = 1) scales of the tokens in the
  // first 512-token block to a repeating `pattern`.
  void SetScales(size_t index, const std::vector<float>& pattern) {
    constexpr size_t kTileSize = gcpp::KVCache::kTileSize;
    for (size_t token = 0; token < kArmBlockSizeInt8; ++token) {
      BF16* scales = HWY_RCAST_ALIGNED(
          BF16*, kv[0].Row(token / kTileSize) + 2 * qkv_dim * kTileSize);
      scales[index * kTileSize + token % kTileSize] =
          hwy::ConvertScalarTo<BF16>(pattern[token % pattern.size()]);
    }
  }

  // Copies KV chunks into odd (+1 byte) unaligned buffers to verify that KV
  // tile scale loads do not rely on BF16 alignment.
  void MakeUnalignedKv() {
    unaligned_kv_bufs.clear();
    unaligned_kv_views.clear();
    unaligned_kv_bufs.reserve(kv.size());
    unaligned_kv_views.reserve(kv.size());
    for (const MatStorageT<int8_t>& chunk : kv) {
      const size_t bytes = chunk.Rows() * chunk.Stride();
      unaligned_kv_bufs.emplace_back(bytes + 1);
      int8_t* dst = unaligned_kv_bufs.back().data() + 1;
      hwy::CopyBytes(chunk.Row(0), dst, bytes);
      MatPtrT<int8_t> view("kv_unaligned", chunk.Extents());
      view.SetPtr(dst, chunk.Stride());
      unaligned_kv_views.push_back(view);
    }
  }

  void Run(hwy::Span<const size_t> starts, hwy::Span<const size_t> lasts,
           MatPtrT<float>& att_out, float* exp_sums, float* max_logits,
           hwy::AlignedVector<uint8_t>* workspace) const {
    const bool use_unaligned = !unaligned_kv_views.empty();
#if HWY_ARCH_ARM_A64
    // Exercise the default-enabled dispatch path and cross-TU opts linkage.
    const std::vector<MatPtr> kvs =
        use_unaligned ? std::vector<MatPtr>(unaligned_kv_views.begin(),
                                            unaligned_kv_views.end())
                      : std::vector<MatPtr>(kv.begin(), kv.end());
    DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulationInt8(
        hwy::Span<const MatPtr>(kvs.data(), kvs.size()), num_queries,
        q_i8.data(), hwy::Span<const float>(q_scales.data(), num_queries),
        starts, lasts, att_cap, att_out, exp_sums, max_logits, workspace);
#else
    const std::vector<MatPtrT<int8_t>> kvs =
        use_unaligned ? unaligned_kv_views
                      : std::vector<MatPtrT<int8_t>>(kv.begin(), kv.end());
    TileFlashAttentionReturnExpSumsAndMaxLogitsBF16</*kArmInt8Opts=*/true>(
        hwy::Span<const MatPtrT<int8_t>>(kvs.data(), kvs.size()), num_queries,
        q_i8.data(), hwy::Span<const float>(q_scales.data(), num_queries),
        starts, lasts, att_cap, att_out, exp_sums, max_logits, workspace);
#endif
  }

  Result Run(const ArmInt8FlashAttentionOpts& opts) const {
    const ScopedArmInt8FlashAttentionOpts scoped_opts(opts);
    Result result{MatStorageT<float>("att_out", Extents2D(num_queries, qkv_dim),
                                     ctx.allocator, MatPadding::kOdd),
                  std::vector<float>(num_queries, 0.0f),
                  std::vector<float>(
                      num_queries, -std::numeric_limits<float>::max() / 2.0f)};
    ZeroInit(result.att_out);
    hwy::AlignedVector<uint8_t> workspace(size_t{1} << 20, 0xFF);  // NaN
    Run(hwy::Span<const size_t>(start_pos), hwy::Span<const size_t>(last_pos),
        result.att_out, result.exp_sums.data(), result.max_logits.data(),
        use_workspace ? &workspace : nullptr);
    return result;
  }

  void CheckChainedCalls(const ArmInt8FlashAttentionOpts& opts, float tol) {
    const ScopedArmInt8FlashAttentionOpts scoped_opts(opts);
    CheckChainedCallsMatchSingleCall(
        [&](auto&&... args) HWY_ATTR { Run(args...); }, ctx, num_queries,
        qkv_dim, hwy::Span<const size_t>(start_pos),
        hwy::Span<const size_t>(last_pos),
        /*num_chunks=*/3, "ArmInt8Opts", tol);
  }

  const size_t num_queries;
  const size_t qkv_dim;
  const size_t seq_len;
  float att_cap = 0.0f;
  bool use_workspace = true;
  ThreadingArgs threading_args;
  mutable ThreadingContext ctx{threading_args};
  std::vector<MatStorageT<int8_t>> kv;
  std::vector<std::vector<int8_t>> unaligned_kv_bufs;
  std::vector<MatPtrT<int8_t>> unaligned_kv_views;
  hwy::AlignedVector<int8_t> q_i8;
  hwy::AlignedVector<float> q_scales;
  std::vector<size_t> start_pos;
  std::vector<size_t> last_pos;
};

// Checks that the bit-exact options do not change the results. +0 equals -0
// because the order of `Max` may differ, and NaN equals NaN.
void CheckArmInt8OptsBitExact(const char* name,
                              const ArmInt8OptsTestSetup& setup) {
  const ArmInt8OptsTestSetup::Result expected = setup.Run({});
  for (const ArmInt8FlashAttentionOpts& opts :
       {ArmInt8FlashAttentionOpts{.qk_tile32 = true},
        ArmInt8FlashAttentionOpts{.sv_contiguous = true},
        ArmInt8FlashAttentionOpts{.qk_tile32 = true, .sv_contiguous = true}}) {
    const ArmInt8OptsTestSetup::Result actual = setup.Run(opts);
    size_t num_different = 0;
    const auto compare = [&](float a, float b) {
      num_different += !(a == b || (std::isnan(a) && std::isnan(b)));
    };
    for (size_t q = 0; q < setup.num_queries; ++q) {
      compare(expected.exp_sums[q], actual.exp_sums[q]);
      compare(expected.max_logits[q], actual.max_logits[q]);
      for (size_t i = 0; i < setup.qkv_dim; ++i) {
        compare(expected.att_out.Row(q)[i], actual.att_out.Row(q)[i]);
      }
    }
    EXPECT_EQ(num_different, size_t{0})
        << name << " q=" << setup.num_queries << " start=" << setup.start_pos[0]
        << " qk_tile32=" << opts.qk_tile32
        << " sv_contiguous=" << opts.sv_contiguous;
  }
}

void TestArmInt8OptsBitExact() {
  if (hn::Lanes(hn::ScalableTag<BF16>()) > 32) {
    GTEST_SKIP() << "MatrixAccumulation requires vectors of at most 512 bits.";
  }

  // Verify `SetArmInt8FlashAttentionOpts` updates both fields and restores them
  // on scope exit so the bit-exact comparisons below cannot pass vacuously.
  {
    const ScopedArmInt8FlashAttentionOpts guard({.qk_tile32 = true});
    EXPECT_TRUE(GetArmInt8FlashAttentionOpts().qk_tile32);
    EXPECT_FALSE(GetArmInt8FlashAttentionOpts().sv_contiguous);
  }
  EXPECT_FALSE(GetArmInt8FlashAttentionOpts().qk_tile32);
  EXPECT_FALSE(GetArmInt8FlashAttentionOpts().sv_contiguous);
  {
    const ScopedArmInt8FlashAttentionOpts guard(
        {.qk_tile32 = true, .sv_contiguous = true});
    EXPECT_TRUE(GetArmInt8FlashAttentionOpts().qk_tile32);
    EXPECT_TRUE(GetArmInt8FlashAttentionOpts().sv_contiguous);
  }
  EXPECT_FALSE(GetArmInt8FlashAttentionOpts().qk_tile32);
  EXPECT_FALSE(GetArmInt8FlashAttentionOpts().sv_contiguous);

  CheckArmInt8OptsBitExact("d256", ArmInt8OptsTestSetup(24, 256, 1024));
  CheckArmInt8OptsBitExact("q72", ArmInt8OptsTestSetup(72, 64, 1056));
  // Short sequence (< 1 tile): exercises num_full_tiles == 0 and odd rem_groups
  // (actual_block_size = 24, rem_groups = 3).
  CheckArmInt8OptsBitExact("short seq_len 20",
                           ArmInt8OptsTestSetup(10, 64, 20));
  {
    // Padded KV rows exercise kv_tile_stride_bytes > packed tile byte size.
    ArmInt8OptsTestSetup setup(10, 64, 640, {}, TestDataDistribution::kGaussian,
                               MatPadding::kOdd);
    EXPECT_GT(setup.kv[0].Stride(), setup.kv[0].Cols());
    CheckArmInt8OptsBitExact("strided kOdd KV chunks", setup);
  }
  {
    ArmInt8OptsTestSetup setup(37, 64, 1100, {},
                               TestDataDistribution::kGaussianWithOutliers);
    setup.att_cap = 30.0f;
    setup.SetMixedRanges();
    CheckArmInt8OptsBitExact("softcap, mixed ranges", setup);
  }
  {
    // Of the four blocks, the first and third span two chunks. The second and
    // the partial last one are inside a chunk, but do not start at its start.
    ArmInt8OptsTestSetup setup(17, 64, 1696, {3, 40});
    setup.SetMixedRanges();
    CheckArmInt8OptsBitExact("split KV", setup);
    setup.CheckChainedCalls({.qk_tile32 = true, .sv_contiguous = true}, 5e-3f);
  }
  for (size_t num_queries = 1; num_queries <= 13; ++num_queries) {
    CheckArmInt8OptsBitExact("query count",
                             ArmInt8OptsTestSetup(num_queries, 64, 576));
  }
  for (size_t start : {8, 16, 24}) {
    ArmInt8OptsTestSetup setup(10, 64, 640);
    setup.start_pos.assign(setup.num_queries, start);
    CheckArmInt8OptsBitExact("start inside tile", setup);
  }
  {
    ArmInt8OptsTestSetup setup(10, 64, 1024);
    setup.SetScales(/*index=*/1, {0.0f});
    CheckArmInt8OptsBitExact("zero V scales", setup);
  }
  {
    ArmInt8OptsTestSetup setup(10, 64, 1024);
    setup.att_cap = 30.0f;
    setup.q_scales[0] = 0.0f;
    setup.q_scales[3] *= -1.0f;
    setup.SetScales(/*index=*/0, {0.0f, -0.02f, 0.02f});
    CheckArmInt8OptsBitExact("zero and negative Q and K scales", setup);
  }
  {
    ArmInt8OptsTestSetup setup(10, 64, 1024);
    setup.SetScales(/*index=*/1,
                    {-1.5f, std::numeric_limits<float>::quiet_NaN(), 0.02f});
    CheckArmInt8OptsBitExact("negative and NaN V scales", setup);
  }
  {
    // Trailing tiles past the end of `kv` clamp to the last tile; the
    // contiguous SV path must fall back instead of stepping past the chunk.
    ArmInt8OptsTestSetup setup(10, 64, 576);
    setup.last_pos.assign(setup.num_queries, 639);
    CheckArmInt8OptsBitExact("clamped trailing tiles", setup);
  }
  {
    ArmInt8OptsTestSetup setup(10, 64, 640);
    setup.use_workspace = false;
    CheckArmInt8OptsBitExact("null worker_workspace", setup);
  }
  {
    // Non-overlapping sliding windows emit {SIZE_MAX, 0} empty query ranges.
    ArmInt8OptsTestSetup setup(10, 64, 640);
    setup.start_pos[1] = std::numeric_limits<size_t>::max();
    setup.last_pos[1] = 0;
    setup.start_pos[4] = std::numeric_limits<size_t>::max();
    setup.last_pos[4] = 0;
    setup.start_pos[5] = std::numeric_limits<size_t>::max();
    setup.last_pos[5] = 0;
    CheckArmInt8OptsBitExact("empty query ranges", setup);
  }
  {
    ArmInt8OptsTestSetup setup(10, 64, 640);
    setup.MakeUnalignedKv();
    CheckArmInt8OptsBitExact("unaligned +1-byte KV tiles", setup);
  }
}

// Compares the quantized weights of one block with those of the baseline, both
// with `block_max == nullptr` and with precomputed `block_max`.
void VerifySinglePassQuantWeights(
    const char* name, size_t num_tokens,
    const std::vector<float>& v_scale_pattern,
    const hwy::AlignedVector<float>& input_logits) {
  constexpr size_t kBlockSize = kArmBlockSizeInt8;
  constexpr size_t kNumQueries = 8;
  ArmInt8OptsTestSetup setup(kNumQueries, 64, kBlockSize);
  setup.SetScales(/*index=*/1, v_scale_pattern);
  setup.last_pos.assign(kNumQueries, num_tokens - 1);

  constexpr size_t kTileSize = gcpp::KVCache::kTileSize;
  GroupInfo group_infos[kBlockSize / 8];
  for (size_t g = 0; g < kBlockSize / 8; ++g) {
    const int8_t* tile = setup.kv[0].Row(g / 4);
    group_infos[g].v_scales =
        tile + 2 * setup.qkv_dim * kTileSize + kTileSize * sizeof(BF16);
    group_infos[g].token_in_tile = (g % 4) * 8;
  }

  static constexpr float kInitMaxLogit =
      -std::numeric_limits<float>::max() / 2.0f;
  struct State {
    std::vector<float> max_logits =
        std::vector<float>(kNumQueries, kInitMaxLogit);
    std::vector<float> exp_sums = std::vector<float>(kNumQueries, 0.0f);
    HWY_ALIGN float scales_old[kNumQueries] = {1, 1, 1, 1, 1, 1, 1, 1};
    HWY_ALIGN uint8_t weights[kBlockSize * kNumQueries];
    HWY_ALIGN float w_scales[kNumQueries];
  };

  const hn::Full128<float> df;
  hwy::AlignedVector<float> logits_baseline = input_logits;
  State expected;
  HWY_ALIGN float block_max[kNumQueries];
  HWY_ALIGN float q_scales_new[kNumQueries];
  for (size_t q = 0; q < kNumQueries; ++q) {
    float* q_logits = logits_baseline.data() + q * kBlockSize;
    block_max[q] = FindBlockMaxSingleQuery(df, q_logits, kBlockSize);
    UpdateOnlineSoftmaxSingleQuery(
        df, q_logits, kBlockSize, q, block_max[q], expected.max_logits.data(),
        expected.exp_sums.data(), q, expected.scales_old, q_scales_new);
  }
  QuantizeAndPackSoftmaxProbs(df, hn::Full128<BF16>(), 0, kNumQueries,
                              kBlockSize, setup.qkv_dim, q_scales_new,
                              logits_baseline.data(), group_infos,
                              expected.weights, expected.w_scales);

  HWY_ALIGN float v_scales[kBlockSize];
  HWY_ALIGN float ln_v_scales[kBlockSize];
  PrepromoteBlockVScalesInt8Opt(group_infos, kBlockSize / 8, v_scales,
                                ln_v_scales);

  for (bool pass_block_max : {false, true}) {
    SCOPED_TRACE(pass_block_max);
    State actual;
    UpdateOnlineSoftmaxSinglePassInt8Opt(
        0, kNumQueries, 0, kBlockSize, hwy::Span<const size_t>(setup.start_pos),
        hwy::Span<const size_t>(setup.last_pos), input_logits.data(),
        pass_block_max ? block_max : nullptr, v_scales, ln_v_scales,
        actual.max_logits.data(), actual.exp_sums.data(), actual.scales_old,
        actual.weights, actual.w_scales);

    int max_diff = 0;
    int max_weight_per_query[kNumQueries] = {};
    for (size_t g = 0; g < kBlockSize / 8; ++g) {
      for (size_t q = 0; q < kNumQueries; ++q) {
        const size_t base = g * 64 + (q / 2) * 16 + (q % 2) * 8;
        for (size_t k = 0; k < 8; ++k) {
          const size_t idx = base + k;
          max_diff = std::max(max_diff, std::abs(int{expected.weights[idx]} -
                                                 int{actual.weights[idx]}));
          max_weight_per_query[q] =
              std::max(max_weight_per_query[q], int{actual.weights[idx]});
        }
      }
    }
    EXPECT_LE(max_diff, 1) << name << " pass_block_max=" << pass_block_max;
    for (size_t q = 0; q < kNumQueries; ++q) {
      EXPECT_TRUE(std::isfinite(actual.exp_sums[q])) << name << " q=" << q;
      EXPECT_TRUE(std::isfinite(actual.max_logits[q])) << name << " q=" << q;
      EXPECT_TRUE(std::isfinite(actual.w_scales[q])) << name << " q=" << q;
      EXPECT_EQ(actual.max_logits[q], expected.max_logits[q])
          << name << " pass_block_max=" << pass_block_max << " q=" << q;
      EXPECT_NEAR(actual.exp_sums[q] / expected.exp_sums[q], 1.0f, 1e-5f)
          << name << " pass_block_max=" << pass_block_max << " q=" << q;
      EXPECT_EQ(actual.scales_old[q], expected.scales_old[q])
          << name << " pass_block_max=" << pass_block_max << " q=" << q;
      EXPECT_EQ(max_weight_per_query[q], 255)
          << name << " pass_block_max=" << pass_block_max << " q=" << q;
      EXPECT_NEAR(actual.w_scales[q] / expected.w_scales[q], 1.0f, 3e-5f)
          << name << " pass_block_max=" << pass_block_max << " q=" << q;
    }
  }
}

void CheckSinglePassQuantWeights(const char* name, float logit_stddev,
                                 size_t num_tokens,
                                 const std::vector<float>& v_scale_pattern,
                                 float logit_offset = 0.0f) {
  constexpr size_t kBlockSize = kArmBlockSizeInt8;
  constexpr size_t kNumQueries = 8;
  std::mt19937 rng(1000);
  std::normal_distribution<float> dist(logit_offset, logit_stddev);
  hwy::AlignedVector<float> logits(kNumQueries * kBlockSize, kMaskedLogitVal);
  for (size_t i = 0; i < logits.size(); ++i) {
    if (i % kBlockSize < num_tokens) logits[i] = dist(rng);
  }
  VerifySinglePassQuantWeights(name, num_tokens, v_scale_pattern, logits);
}

void TestArmInt8SinglePassQuantWeights() {
  CheckSinglePassQuantWeights("near-uniform", 0.25f, 512, {0.05f, 2.0f, 0.7f});
  std::vector<float> outliers(64, 0.7f);
  outliers[5] = 200.0f;
  CheckSinglePassQuantWeights("peaked, outliers", 4.0f, 512, outliers);
  // V scale / maximum weight overflows for the masked tokens.
  std::vector<float> overflow(512, 1e-20f);
  std::fill(overflow.begin() + 256, overflow.end(), 1e18f);
  CheckSinglePassQuantWeights("overflow", 1.0f, 256, overflow);
  // Medium and large |m| offsets and max finite BF16 V scale must stay accurate
  // without cancellation or +inf overflow.
  for (float offset : {-257.0f, -256.0f, -250.0f, 250.0f, 256.0f, 257.0f,
                       -10000.0f, 10000.0f}) {
    SCOPED_TRACE(offset);
    CheckSinglePassQuantWeights("offset m", 2.0f, 512, {0.5f, 2.0f}, offset);
  }
  CheckSinglePassQuantWeights("huge +m max bf16 v_scale", 1.0f, 512,
                              {3.38953139e38f}, 524288.0f);

  // Unmasked row with huge V scale on a token whose FastExpMinusOrZero flushes
  // to zero (e.g. [0, -90] with scales [2^-20, 2^120]) and right across the
  // exact flush-to-zero boundary (-87.0 .. -90.0) must never zero surviving
  // tokens and must match baseline within <= 1.
  std::vector<float> extreme_scales(kArmBlockSizeInt8, std::ldexp(1.0f, -20));
  extreme_scales[1] = std::ldexp(1.0f, 120);
  for (float tail_logit :
       {-87.0f, -87.33654f, -87.5f, -87.6831131f, -87.6831207f, -87.6831284f,
        -88.0f, -89.0f, -90.0f}) {
    SCOPED_TRACE(tail_logit);
    hwy::AlignedVector<float> logits(8 * kArmBlockSizeInt8, kMaskedLogitVal);
    for (size_t q = 0; q < 8; ++q) {
      logits[q * kArmBlockSizeInt8 + 0] = 0.0f;
      logits[q * kArmBlockSizeInt8 + 1] = tail_logit;
    }
    VerifySinglePassQuantWeights("flush-to-zero boundary", 2, extreme_scales,
                                 logits);
  }

  // When all unmasked logits in an active block are NaN, -inf, or <=
  // kMaskedLogitVal while `max_logits` starts at -FLT_MAX / 2, masked sentinel
  // lanes must never be treated as active (w_scales == 0, state untouched).
  {
    constexpr size_t kBlockSize = kArmBlockSizeInt8;
    constexpr size_t kNumQueries = 8;
    static constexpr float kInitMaxLogit =
        -std::numeric_limits<float>::max() / 2.0f;
    const std::vector<size_t> starts(kNumQueries, 0);
    const std::vector<size_t> lasts(kNumQueries, 15);
    HWY_ALIGN float v_scales[kBlockSize];
    HWY_ALIGN float ln_v_scales[kBlockSize];
    std::fill_n(v_scales, kBlockSize, 1.0f);
    std::fill_n(ln_v_scales, kBlockSize, 0.0f);
    const hn::Full128<float> df;
    for (float bad_logit :
         {kMaskedLogitVal, -1e38f, -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::quiet_NaN()}) {
      SCOPED_TRACE(bad_logit);
      hwy::AlignedVector<float> logits(kNumQueries * kBlockSize,
                                       kMaskedLogitVal);
      for (size_t q = 0; q < kNumQueries; ++q) {
        for (size_t t = 0; t <= 15; ++t) {
          logits[q * kBlockSize + t] = bad_logit;
        }
      }
      HWY_ALIGN float precomputed_bm[kNumQueries];
      for (size_t q = 0; q < kNumQueries; ++q) {
        precomputed_bm[q] = FindBlockMaxSingleQuery(
            df, logits.data() + q * kBlockSize, kBlockSize);
      }
      for (bool pass_block_max : {false, true}) {
        SCOPED_TRACE(pass_block_max);
        std::vector<float> max_logits(kNumQueries, kInitMaxLogit);
        std::vector<float> exp_sums(kNumQueries, 0.0f);
        HWY_ALIGN float scales_old[kNumQueries] = {1, 1, 1, 1, 1, 1, 1, 1};
        HWY_ALIGN uint8_t weights[kBlockSize * kNumQueries] = {};
        HWY_ALIGN float w_scales[kNumQueries];
        UpdateOnlineSoftmaxSinglePassInt8Opt(
            0, kNumQueries, 0, kBlockSize, hwy::Span<const size_t>(starts),
            hwy::Span<const size_t>(lasts), logits.data(),
            pass_block_max ? precomputed_bm : nullptr, v_scales, ln_v_scales,
            max_logits.data(), exp_sums.data(), scales_old, weights, w_scales);
        for (size_t q = 0; q < kNumQueries; ++q) {
          EXPECT_EQ(max_logits[q], kInitMaxLogit) << "q=" << q;
          EXPECT_EQ(exp_sums[q], 0.0f) << "q=" << q;
          EXPECT_EQ(scales_old[q], 1.0f) << "q=" << q;
          EXPECT_EQ(w_scales[q], 0.0f) << "q=" << q;
        }
      }
    }
  }
}

// Checks that the results of `single_pass_quant` are close to the baseline.
void CheckArmInt8SinglePassQuant(const char* name,
                                 const ArmInt8OptsTestSetup& setup) {
  const ArmInt8OptsTestSetup::Result expected = setup.Run({});
  for (const ArmInt8FlashAttentionOpts& opts :
       {ArmInt8FlashAttentionOpts{.single_pass_quant = true},
        ArmInt8FlashAttentionOpts{.qk_tile32 = true, .single_pass_quant = true},
        ArmInt8FlashAttentionOpts{.sv_contiguous = true,
                                  .single_pass_quant = true},
        ArmInt8FlashAttentionOpts{.qk_tile32 = true,
                                  .sv_contiguous = true,
                                  .single_pass_quant = true}}) {
    const ArmInt8OptsTestSetup::Result actual = setup.Run(opts);
    double sum_sq_diff = 0.0;
    double sum_sq = 0.0;
    double max_sum_error = 0.0;
    for (size_t q = 0; q < setup.num_queries; ++q) {
      EXPECT_TRUE(std::isfinite(actual.exp_sums[q]))
          << name << " q=" << q << " qk=" << opts.qk_tile32
          << " sv=" << opts.sv_contiguous;
      EXPECT_TRUE(std::isfinite(actual.max_logits[q]))
          << name << " q=" << q << " qk=" << opts.qk_tile32
          << " sv=" << opts.sv_contiguous;
      EXPECT_EQ(expected.max_logits[q], actual.max_logits[q])
          << name << " q=" << q << " qk=" << opts.qk_tile32
          << " sv=" << opts.sv_contiguous;
      if (expected.exp_sums[q] == 0.0f) {
        EXPECT_EQ(actual.exp_sums[q], 0.0f)
            << name << " q=" << q << " qk=" << opts.qk_tile32
            << " sv=" << opts.sv_contiguous;
      } else {
        max_sum_error = std::max<double>(
            max_sum_error,
            std::abs(actual.exp_sums[q] / expected.exp_sums[q] - 1.0f));
      }
      for (size_t i = 0; i < setup.qkv_dim; ++i) {
        const double e = expected.att_out.Row(q)[i];
        const double diff = actual.att_out.Row(q)[i] - e;
        sum_sq_diff += diff * diff;
        sum_sq += e * e;
      }
    }
    EXPECT_LT(std::sqrt(sum_sq_diff / sum_sq), 5e-4)
        << name << " qk=" << opts.qk_tile32 << " sv=" << opts.sv_contiguous;
    EXPECT_LT(max_sum_error, 1e-5)
        << name << " qk=" << opts.qk_tile32 << " sv=" << opts.sv_contiguous;
  }
}

void TestArmInt8SinglePassQuant() {
  if (hn::Lanes(hn::ScalableTag<BF16>()) > 32) {
    GTEST_SKIP() << "MatrixAccumulation requires vectors of at most 512 bits.";
  }

  {
    const ScopedArmInt8FlashAttentionOpts guard({.single_pass_quant = true});
    EXPECT_TRUE(GetArmInt8FlashAttentionOpts().single_pass_quant);
    EXPECT_FALSE(GetArmInt8FlashAttentionOpts().qk_tile32);
    EXPECT_FALSE(GetArmInt8FlashAttentionOpts().sv_contiguous);
  }
  EXPECT_FALSE(GetArmInt8FlashAttentionOpts().single_pass_quant);

  // The logits have about this standard deviation (including large |m| = 1e4).
  for (float logit_scale : {0.25f, 1.0f, 30.0f, 10000.0f}) {
    SCOPED_TRACE(logit_scale);
    ArmInt8OptsTestSetup setup(64, 64, 1152);
    for (float& q_scale : setup.q_scales) q_scale *= logit_scale;
    CheckArmInt8SinglePassQuant("logit scale", setup);
  }
  CheckArmInt8SinglePassQuant("d256", ArmInt8OptsTestSetup(17, 256, 1152));
  {
    ArmInt8OptsTestSetup setup(37, 64, 1100, {},
                               TestDataDistribution::kGaussianWithOutliers);
    setup.att_cap = 30.0f;
    setup.SetMixedRanges();
    CheckArmInt8SinglePassQuant("softcap, mixed ranges", setup);
  }
  {
    ArmInt8OptsTestSetup setup(19, 128, 1664, {5, 36});
    setup.SetMixedRanges();
    CheckArmInt8SinglePassQuant("split KV", setup);
    setup.CheckChainedCalls(
        {.qk_tile32 = true, .sv_contiguous = true, .single_pass_quant = true},
        5e-3f);
  }
  {
    // Tokens with a V scale which is not finite and positive (or subnormal /
    // <= 1e-30f) are ignored (both mixed with positive scales and when an
    // entire block has none).
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    struct ScalePair {
      const char* label;
      std::vector<float> zero;
      std::vector<float> bad;
    };
    const ScalePair patterns[] = {
        {"mixed bad V scales",
         {0.0f, 0.0f, 0.0f, 0.02f},
         {-1.5f, nan, inf, 0.02f}},
        {"all bad V scales", {0.0f}, {-1.5f, nan, inf}},
        {"subnormal and <= 1e-30 V scales", {0.0f}, {1e-40f, 1e-35f}},
    };
    ArmInt8OptsTestSetup setup(11, 64, 1024);
    for (const ScalePair& p : patterns) {
      SCOPED_TRACE(p.label);
      setup.SetScales(/*index=*/1, p.zero);
      CheckArmInt8SinglePassQuant("zero V scales", setup);
      const ArmInt8OptsTestSetup::Result expected =
          setup.Run({.single_pass_quant = true});
      setup.SetScales(/*index=*/1, p.bad);
      const ArmInt8OptsTestSetup::Result actual =
          setup.Run({.single_pass_quant = true});
      for (size_t q = 0; q < setup.num_queries; ++q) {
        for (size_t i = 0; i < setup.qkv_dim; ++i) {
          EXPECT_EQ(expected.att_out.Row(q)[i], actual.att_out.Row(q)[i])
              << p.label << " q=" << q << " i=" << i;
        }
      }
    }
  }
  {
    // Clamped trailing tiles past the end of `kv`.
    ArmInt8OptsTestSetup setup(10, 64, 576);
    setup.last_pos.assign(setup.num_queries, 639);
    CheckArmInt8SinglePassQuant("clamped trailing tiles", setup);
  }
  {
    // Fallback allocation when `worker_workspace == nullptr`.
    ArmInt8OptsTestSetup setup(10, 64, 640);
    setup.use_workspace = false;
    CheckArmInt8SinglePassQuant("null worker_workspace", setup);
  }
  {
    // Odd (+1 byte) unaligned KV buffer.
    ArmInt8OptsTestSetup setup(10, 64, 640);
    setup.MakeUnalignedKv();
    CheckArmInt8SinglePassQuant("unaligned +1-byte KV tiles", setup);
  }
  {
    // Non-overlapping sliding windows emit {SIZE_MAX, 0} empty query ranges.
    ArmInt8OptsTestSetup setup(10, 64, 640);
    setup.start_pos[1] = std::numeric_limits<size_t>::max();
    setup.last_pos[1] = 0;
    setup.start_pos[4] = std::numeric_limits<size_t>::max();
    setup.last_pos[4] = 0;
    setup.start_pos[5] = std::numeric_limits<size_t>::max();
    setup.last_pos[5] = 0;
    CheckArmInt8SinglePassQuant("empty {SIZE_MAX, 0} ranges", setup);
  }
  {
    // In-block empty range {100, 50} (start > last) must be skipped identically
    // by baseline and single-pass without aborting or corrupting state.
    ArmInt8OptsTestSetup setup(8, 64, 640);
    setup.start_pos[1] = 100;
    setup.last_pos[1] = 50;
    setup.start_pos[4] = 100;
    setup.last_pos[4] = 50;
    setup.start_pos[5] = 100;
    setup.last_pos[5] = 50;
    CheckArmInt8SinglePassQuant("empty {100, 50} ranges", setup);
    const float kInitMax = -std::numeric_limits<float>::max() / 2.0f;
    const ArmInt8OptsTestSetup::Result actual = setup.Run(
        {.qk_tile32 = true, .sv_contiguous = true, .single_pass_quant = true});
    for (size_t q : {1, 4, 5}) {
      EXPECT_EQ(actual.max_logits[q], kInitMax) << "q=" << q;
      EXPECT_EQ(actual.exp_sums[q], 0.0f) << "q=" << q;
      for (size_t i = 0; i < setup.qkv_dim; ++i) {
        EXPECT_EQ(actual.att_out.Row(q)[i], 0.0f) << "q=" << q << " i=" << i;
      }
    }
  }
  {
    // End-to-end mask-bypass regression: when all unmasked logits in an active
    // block are NaN, -inf, or <= kMaskedLogitVal while `max_logits` starts at
    // -FLT_MAX / 2, masked V tokens must never leak into `att_out` and output
    // must remain cleanly zero across both baseline and opt paths.
    constexpr float kInitMax = -std::numeric_limits<float>::max() / 2.0f;
    struct BadLogitCase {
      const char* label;
      float q_scale;
      float k_scale;
    };
    const BadLogitCase cases[] = {
        {"all-NaN unmasked logits", 1.0f,
         std::numeric_limits<float>::quiet_NaN()},
        {"all--inf unmasked logits", -1.0f,
         std::numeric_limits<float>::infinity()},
        {"all-<=kMaskedLogitVal unmasked logits", -1e35f, 1.0f},
    };
    for (const BadLogitCase& c : cases) {
      SCOPED_TRACE(c.label);
      ArmInt8OptsTestSetup setup(8, 64, kArmBlockSizeInt8);
      setup.last_pos.assign(setup.num_queries, 15);
      // Force strictly positive K.Q dot products (+64) on tile 0 while keeping
      // non-zero V data and positive V scales in masked tokens 16..511.
      std::fill(setup.q_i8.begin(), setup.q_i8.end(), int8_t{1});
      std::fill_n(setup.kv[0].Row(0), setup.qkv_dim * gcpp::KVCache::kTileSize,
                  int8_t{1});
      std::fill(setup.q_scales.begin(), setup.q_scales.end(), c.q_scale);
      setup.SetScales(/*index=*/0, {c.k_scale});
      for (const ArmInt8FlashAttentionOpts& opts :
           {ArmInt8FlashAttentionOpts{},
            ArmInt8FlashAttentionOpts{.qk_tile32 = true},
            ArmInt8FlashAttentionOpts{.single_pass_quant = true},
            ArmInt8FlashAttentionOpts{.qk_tile32 = true,
                                      .sv_contiguous = true,
                                      .single_pass_quant = true}}) {
        const ArmInt8OptsTestSetup::Result res = setup.Run(opts);
        for (size_t q = 0; q < setup.num_queries; ++q) {
          EXPECT_EQ(res.max_logits[q], kInitMax)
              << c.label << " q=" << q << " qk=" << opts.qk_tile32
              << " sv=" << opts.sv_contiguous
              << " sp=" << opts.single_pass_quant;
          EXPECT_EQ(res.exp_sums[q], 0.0f)
              << c.label << " q=" << q << " qk=" << opts.qk_tile32
              << " sv=" << opts.sv_contiguous
              << " sp=" << opts.single_pass_quant;
          for (size_t i = 0; i < setup.qkv_dim; ++i) {
            EXPECT_EQ(res.att_out.Row(q)[i], 0.0f)
                << c.label << " q=" << q << " i=" << i
                << " qk=" << opts.qk_tile32 << " sv=" << opts.sv_contiguous
                << " sp=" << opts.single_pass_quant;
          }
        }
      }
    }
  }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace gcpp {
HWY_BEFORE_TEST(FlashAttentionTest);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestAttention);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestTiledFlashAttention);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestTiledFlashAttentionSplitKV);

HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestTiledFlashAttentionBF16);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest,
                      TestTiledFlashAttentionBF16MatrixAccumulation);
HWY_EXPORT_AND_TEST_BEST_P(FlashAttentionTest, TestTiledFlashAttentionAMX);
HWY_EXPORT_AND_TEST_BEST_P(FlashAttentionTest, TestTiledFlashAttentionAMXInt8);

HWY_EXPORT_AND_TEST_P(
    FlashAttentionTest,
    TestTiledFlashAttentionBF16MatrixAccumulationLargeVerification);
HWY_EXPORT_AND_TEST_BEST_P(FlashAttentionTest,
                           TestTiledFlashAttentionAMXLargeVerification);
HWY_EXPORT_AND_TEST_BEST_P(FlashAttentionTest,
                           TestTiledFlashAttentionAMXInt8LargeVerification);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest,
                      TestTiledFlashAttentionAMXInt8Fallback);
HWY_EXPORT_AND_TEST_P(
    FlashAttentionTest,
    TestTiledFlashAttentionInt8MatrixAccumulationLargeVerification);

HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestTiledFlashAttentionInt8);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestTiledFlashAttentionInt8BF16);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestTiledFlashAttentionInt8Int16);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest,
                      TestTiledFlashAttentionInt8MatrixAccumulation);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestArmInt8OptsBitExact);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestArmInt8SinglePassQuantWeights);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestArmInt8SinglePassQuant);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest,
                      TestTiledFlashAttentionMixedQueryRanges);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest, TestTiledFlashAttentionChainedCalls);
HWY_EXPORT_AND_TEST_P(FlashAttentionTest,
                      TestTiledFlashAttentionMatrixAccumulationChainedCalls);
HWY_EXPORT_AND_TEST_BEST_P(FlashAttentionTest,
                           TestTiledFlashAttentionAMXChainedCalls);

HWY_AFTER_TEST();

}  // namespace gcpp

#endif
