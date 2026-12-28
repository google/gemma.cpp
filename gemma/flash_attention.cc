// Copyright 2025 Google LLC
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

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "compression/types.h"  // GEMMA_DISABLED_TARGETS
#include "gemma/flash_attention_arm_opts.h"
#include "gemma/flash_structs.h"
#include "gemma/kv_cache.h"
#include "gemma/query.h"
#include "util/basics.h"
#include "util/threading_context.h"
#include "util/zones.h"
#include "hwy/base.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS GEMMA_DISABLED_TARGETS
#endif  // HWY_DISABLED_TARGETS

#include "gemma/activations.h"
#include "gemma/configs.h"  // kMaxQKVDim
#include "util/threading.h"
#include "hwy/profiler.h"

// Compiles this file for multiple architectures via "foreach_target.h", to
// which we pass the filename via macro 'argument'.
// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gemma/flash_attention.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
// After highway.h
#include "compression/compress-inl.h"
#include "gemma/attention.h"
#include "gemma/flash_attention.h"
#include "gemma/flash_attention_amx-inl.h"
#include "gemma/flash_attention_arm-inl.h"
#include "ops/matmul-inl.h"
#include "ops/ops-inl.h"
#include "hwy/contrib/math/fast_math-inl.h"

HWY_BEFORE_NAMESPACE();
namespace gcpp {
namespace HWY_NAMESPACE {

// Updates q in place for RMSNorm and positional encoding.
void RMSNormAndPositionalEncoding(const size_t num_tokens, const QBatch& qbatch,
                                  MatPtrT<float>& q,
                                  const MatPtr& query_norm_scale,
                                  const size_t layer_idx,
                                  const AttentionActivationsPtrs& activations,
                                  ThreadingContext& ctx) {
  const LayerConfig& layer_config = activations.config.layer_configs[layer_idx];
  const float query_scale = activations.query_scale;
  const hwy::Divisor div_qbatch(qbatch.Size());

  const auto func = [&](const size_t task, size_t worker) HWY_ATTR {
    GCPP_ZONE(ctx, worker, Zones::kFlashAttentionRmsNormAndPositionalEncoding);
    size_t qi = div_qbatch.Remainder(task);
    size_t batch_idx = div_qbatch.Divide(task);
    const size_t tq_idx = qbatch.Size() * batch_idx + qi;
    // Find the token position in the query and calculate
    // the range of cache positions to attend to.
    constexpr size_t offset = 0;  // placeholder, do not remove
    const size_t pos = qbatch.Pos(qi) + batch_idx + offset;
    float q_scale = query_scale;
    for (size_t h = 0; h < layer_config.heads; ++h) {
      float* HWY_RESTRICT q_row = q.Row(tq_idx) + h * layer_config.qkv_dim;
      // Apply rope and scaling to Q.
      if (query_norm_scale.HasPtr()) {
        CallUpcasted(&query_norm_scale, [&](const auto* weights_t) {
          RMSNormInplace(weights_t->PackedScale1(), /*w_ofs=*/0, q_row,
                         layer_config.qkv_dim, ctx, worker);
        });
      } else if (layer_config.post_qk == PostQKType::NormLocalRope ||
                 layer_config.use_qk_norm) {
        RMSNormNoScaleInplace(q_row, layer_config.qkv_dim, ctx, worker);
      }
      PositionalEncodingQK(q_row, layer_idx, activations, ctx, worker, pos,
                           q_scale);
    }
  };

  {
    // kHierarchical is not worth the extra sync overhead because the tasks are
    // very lightweight.
    ParallelFor(Parallelism::kFlat, num_tokens * qbatch.Size(), ctx,
                /*cluster_idx=*/0, Callers::kFlashRMSNormAndPositionalEncoding,
                func);
  }
}

// Zeroes out kVTileSize of the given vectors.
template <size_t kVTileSize, class DF, class VF = hn::Vec<DF>>
HWY_INLINE void ZeroResults(DF df, VF& sum0, VF& HWY_MAYBE_UNUSED sum1,
                            VF& HWY_MAYBE_UNUSED sum2,
                            VF& HWY_MAYBE_UNUSED sum3,
                            VF& HWY_MAYBE_UNUSED sum4,
                            VF& HWY_MAYBE_UNUSED sum5,
                            VF& HWY_MAYBE_UNUSED sum6,
                            VF& HWY_MAYBE_UNUSED sum7) {
  sum0 = hn::Zero(df);
  if constexpr (kVTileSize >= 4) {
    sum1 = hn::Zero(df);
    sum2 = hn::Zero(df);
    sum3 = hn::Zero(df);
  }
  if constexpr (kVTileSize >= 8) {
    sum4 = hn::Zero(df);
    sum5 = hn::Zero(df);
    sum6 = hn::Zero(df);
    sum7 = hn::Zero(df);
  }
}

// Returns a tile of 1, 4 or 8 Q rows by 2NF K Q.K dot products, in float32.
// K is always pre-transposed to shape:
// [seq_len / 2kNF, layers * kv_heads * qkv_dim/2 * 2kNF * 2], where the /2, *2
// represents that pairs of qkv_dim elements are kept together to make best use
// of BF16 dot product instructions.
// Note that this version assumes that Q is float32, and not transposed, and
// HWY_NATIVE_DOT_BF16 is false.
template <size_t kVTileSize, class DF, class VF = hn::Vec<DF>>
HWY_INLINE void QDotKTile148FloatNotNative(
    DF df, const float* HWY_RESTRICT q, const uint32_t* HWY_RESTRICT q_offsets,
    size_t half_cols, const MatPtrT<KV_t>& k, size_t pos, VF& sum00, VF& sum01,
    VF& HWY_MAYBE_UNUSED sum10, VF& HWY_MAYBE_UNUSED sum11,
    VF& HWY_MAYBE_UNUSED sum20, VF& HWY_MAYBE_UNUSED sum21,
    VF& HWY_MAYBE_UNUSED sum30, VF& HWY_MAYBE_UNUSED sum31,
    VF& HWY_MAYBE_UNUSED sum40, VF& HWY_MAYBE_UNUSED sum41,
    VF& HWY_MAYBE_UNUSED sum50, VF& HWY_MAYBE_UNUSED sum51,
    VF& HWY_MAYBE_UNUSED sum60, VF& HWY_MAYBE_UNUSED sum61,
    VF& HWY_MAYBE_UNUSED sum70, VF& HWY_MAYBE_UNUSED sum71) {
  ZeroResults<kVTileSize>(df, sum00, sum10, sum20, sum30, sum40, sum50, sum60,
                          sum70);
  ZeroResults<kVTileSize>(df, sum01, sum11, sum21, sum31, sum41, sum51, sum61,
                          sum71);
  using DBF = hn::ScalableTag<BF16>;
  const DBF dbf;
  using VBF = hn::Vec<DBF>;
  const size_t kNF = hn::Lanes(df);
  const float* HWY_RESTRICT q_base[kVTileSize];
  for (size_t i = 0; i < kVTileSize; ++i) {
    q_base[i] = q + q_offsets[i];
  }
  const BF16* HWY_RESTRICT k_base = k.Row(pos / (2 * kNF));
  for (size_t i = 0; i < half_cols; ++i, k_base += kNF * 4) {
    // TODO(rays): Replace with decompress2.
    VBF k0_vec = hn::LoadU(dbf, k_base);
    VBF k1_vec = hn::LoadU(dbf, k_base + kNF * 2);
    VF k0_even = hn::PromoteEvenTo(df, k0_vec);
    VF k0_odd = hn::PromoteOddTo(df, k0_vec);
    VF k1_even = hn::PromoteEvenTo(df, k1_vec);
    VF k1_odd = hn::PromoteOddTo(df, k1_vec);
    VF q0_even = hn::Set(df, q_base[0][i * 2]);
    VF q0_odd = hn::Set(df, q_base[0][i * 2 + 1]);
    sum00 = hn::MulAdd(q0_even, k0_even, sum00);
    sum01 = hn::MulAdd(q0_even, k1_even, sum01);
    sum00 = hn::MulAdd(q0_odd, k0_odd, sum00);
    sum01 = hn::MulAdd(q0_odd, k1_odd, sum01);
    if constexpr (kVTileSize >= 4) {
      VF q1_even = hn::Set(df, q_base[1][i * 2]);
      VF q1_odd = hn::Set(df, q_base[1][i * 2 + 1]);
      sum10 = hn::MulAdd(q1_even, k0_even, sum10);
      sum11 = hn::MulAdd(q1_even, k1_even, sum11);
      sum10 = hn::MulAdd(q1_odd, k0_odd, sum10);
      sum11 = hn::MulAdd(q1_odd, k1_odd, sum11);
      VF q2_even = hn::Set(df, q_base[2][i * 2]);
      VF q2_odd = hn::Set(df, q_base[2][i * 2 + 1]);
      sum20 = hn::MulAdd(q2_even, k0_even, sum20);
      sum21 = hn::MulAdd(q2_even, k1_even, sum21);
      sum20 = hn::MulAdd(q2_odd, k0_odd, sum20);
      sum21 = hn::MulAdd(q2_odd, k1_odd, sum21);
      VF q3_even = hn::Set(df, q_base[3][i * 2]);
      VF q3_odd = hn::Set(df, q_base[3][i * 2 + 1]);
      sum30 = hn::MulAdd(q3_even, k0_even, sum30);
      sum31 = hn::MulAdd(q3_even, k1_even, sum31);
      sum30 = hn::MulAdd(q3_odd, k0_odd, sum30);
      sum31 = hn::MulAdd(q3_odd, k1_odd, sum31);
    }
    if constexpr (kVTileSize >= 8) {
      VF q4_even = hn::Set(df, q_base[4][i * 2]);
      VF q4_odd = hn::Set(df, q_base[4][i * 2 + 1]);
      sum40 = hn::MulAdd(q4_even, k0_even, sum40);
      sum41 = hn::MulAdd(q4_even, k1_even, sum41);
      sum40 = hn::MulAdd(q4_odd, k0_odd, sum40);
      sum41 = hn::MulAdd(q4_odd, k1_odd, sum41);
      VF q5_even = hn::Set(df, q_base[5][i * 2]);
      VF q5_odd = hn::Set(df, q_base[5][i * 2 + 1]);
      sum50 = hn::MulAdd(q5_even, k0_even, sum50);
      sum51 = hn::MulAdd(q5_even, k1_even, sum51);
      sum50 = hn::MulAdd(q5_odd, k0_odd, sum50);
      sum51 = hn::MulAdd(q5_odd, k1_odd, sum51);
      VF q6_even = hn::Set(df, q_base[6][i * 2]);
      VF q6_odd = hn::Set(df, q_base[6][i * 2 + 1]);
      sum60 = hn::MulAdd(q6_even, k0_even, sum60);
      sum61 = hn::MulAdd(q6_even, k1_even, sum61);
      sum60 = hn::MulAdd(q6_odd, k0_odd, sum60);
      sum61 = hn::MulAdd(q6_odd, k1_odd, sum61);
      VF q7_even = hn::Set(df, q_base[7][i * 2]);
      VF q7_odd = hn::Set(df, q_base[7][i * 2 + 1]);
      sum70 = hn::MulAdd(q7_even, k0_even, sum70);
      sum71 = hn::MulAdd(q7_even, k1_even, sum71);
      sum70 = hn::MulAdd(q7_odd, k0_odd, sum70);
      sum71 = hn::MulAdd(q7_odd, k1_odd, sum71);
    }
  }
}

// Loads an adjacent pair of floats, converts them to BF16, and broadcasts them
// across a vector of BF16 as alternating odd and even elements.
// hn::ReorderDemote2To(dbf, q_1_float, q_1_float); with q1_float containing
// alternating odd and even floats appears not to do this.
HWY_INLINE hn::Vec<hn::ScalableTag<BF16>> DemoteAndBroadcast2ToBF16(
    const float* HWY_RESTRICT base) {
  using DF = hn::ScalableTag<float>;
  const DF df;
  using VF = hn::Vec<DF>;
  VF v_even = hn::Set(df, base[0]);
  VF v_odd = hn::Set(df, base[1]);
  VF interleaved = hn::OddEven(v_odd, v_even);
  return hn::OrderedDemote2To(hn::ScalableTag<BF16>(), interleaved,
                              interleaved);
}

// Returns a tile of 1, 4 or 8 Q rows by 2NF K Q.K dot products, in float32.
// K is always pre-transposed to shape:
// [seq_len / 2kNF, layers * kv_heads * qkv_dim/2 * 2kNF * 2], where the /2, *2
// represents that pairs of qkv_dim elements are kept together to make best use
// of BF16 dot product instructions.
// Note that this version assumes that Q is float32, and not transposed, and
// HWY_NATIVE_DOT_BF16 is true.
template <size_t kVTileSize, class DF, class VF = hn::Vec<DF>>
HWY_INLINE void QDotKTile148FloatNative(
    DF df, const float* HWY_RESTRICT q, const uint32_t* HWY_RESTRICT q_offsets,
    size_t half_cols, const MatPtrT<KV_t>& k, size_t pos, VF& sum00, VF& sum01,
    VF& HWY_MAYBE_UNUSED sum10, VF& HWY_MAYBE_UNUSED sum11,
    VF& HWY_MAYBE_UNUSED sum20, VF& HWY_MAYBE_UNUSED sum21,
    VF& HWY_MAYBE_UNUSED sum30, VF& HWY_MAYBE_UNUSED sum31,
    VF& HWY_MAYBE_UNUSED sum40, VF& HWY_MAYBE_UNUSED sum41,
    VF& HWY_MAYBE_UNUSED sum50, VF& HWY_MAYBE_UNUSED sum51,
    VF& HWY_MAYBE_UNUSED sum60, VF& HWY_MAYBE_UNUSED sum61,
    VF& HWY_MAYBE_UNUSED sum70, VF& HWY_MAYBE_UNUSED sum71) {
  ZeroResults<kVTileSize>(df, sum00, sum10, sum20, sum30, sum40, sum50, sum60,
                          sum70);
  ZeroResults<kVTileSize>(df, sum01, sum11, sum21, sum31, sum41, sum51, sum61,
                          sum71);
  VF unused = hn::Zero(df);
  using DBF = hn::ScalableTag<BF16>;
  const DBF dbf;
  using VBF = hn::Vec<DBF>;
  const size_t kNF = hn::Lanes(df);
  const float* HWY_RESTRICT q_base[kVTileSize];
  for (size_t i = 0; i < kVTileSize; ++i) {
    q_base[i] = q + q_offsets[i];
  }
  const BF16* HWY_RESTRICT k_base = k.Row(pos / (2 * kNF));
  for (size_t i = 0; i < half_cols; ++i, k_base += kNF * 4) {
    VBF kvec0 = hn::LoadU(dbf, k_base);
    VBF kvec1 = hn::LoadU(dbf, k_base + kNF * 2);
    VBF q0_bf16 = DemoteAndBroadcast2ToBF16(q_base[0] + i * 2);
    sum00 = hn::ReorderWidenMulAccumulate(df, q0_bf16, kvec0, sum00, unused);
    sum01 = hn::ReorderWidenMulAccumulate(df, q0_bf16, kvec1, sum01, unused);
    if constexpr (kVTileSize >= 4) {
      VBF q1_bf16 = DemoteAndBroadcast2ToBF16(q_base[1] + i * 2);
      sum10 = hn::ReorderWidenMulAccumulate(df, q1_bf16, kvec0, sum10, unused);
      sum11 = hn::ReorderWidenMulAccumulate(df, q1_bf16, kvec1, sum11, unused);
      VBF q2_bf16 = DemoteAndBroadcast2ToBF16(q_base[2] + i * 2);
      sum20 = hn::ReorderWidenMulAccumulate(df, q2_bf16, kvec0, sum20, unused);
      sum21 = hn::ReorderWidenMulAccumulate(df, q2_bf16, kvec1, sum21, unused);
      VBF q3_bf16 = DemoteAndBroadcast2ToBF16(q_base[3] + i * 2);
      sum30 = hn::ReorderWidenMulAccumulate(df, q3_bf16, kvec0, sum30, unused);
      sum31 = hn::ReorderWidenMulAccumulate(df, q3_bf16, kvec1, sum31, unused);
    }
    if constexpr (kVTileSize >= 8) {
      VBF q4_bf16 = DemoteAndBroadcast2ToBF16(q_base[4] + i * 2);
      sum40 = hn::ReorderWidenMulAccumulate(df, q4_bf16, kvec0, sum40, unused);
      sum41 = hn::ReorderWidenMulAccumulate(df, q4_bf16, kvec1, sum41, unused);
      VBF q5_bf16 = DemoteAndBroadcast2ToBF16(q_base[5] + i * 2);
      sum50 = hn::ReorderWidenMulAccumulate(df, q5_bf16, kvec0, sum50, unused);
      sum51 = hn::ReorderWidenMulAccumulate(df, q5_bf16, kvec1, sum51, unused);
      VBF q6_bf16 = DemoteAndBroadcast2ToBF16(q_base[6] + i * 2);
      sum60 = hn::ReorderWidenMulAccumulate(df, q6_bf16, kvec0, sum60, unused);
      sum61 = hn::ReorderWidenMulAccumulate(df, q6_bf16, kvec1, sum61, unused);
      VBF q7_bf16 = DemoteAndBroadcast2ToBF16(q_base[7] + i * 2);
      sum70 = hn::ReorderWidenMulAccumulate(df, q7_bf16, kvec0, sum70, unused);
      sum71 = hn::ReorderWidenMulAccumulate(df, q7_bf16, kvec1, sum71, unused);
    }
  }
}

// Returns a tile of 1, 4 or 8 Q rows by 2NF K Q.K dot products, in float32.
// K is always pre-transposed to shape:
// [seq_len / 2kNF, layers * kv_heads * qkv_dim/2 * 2kNF * 2], where the /2, *2
// represents that pairs of qkv_dim elements are kept together to make best use
// of BF16 dot product instructions.
// Note that this is optimized for the case where q and k are bf16, but there is
// no native_bf16 instruction.
template <size_t kVTileSize, class DF, class VF = hn::Vec<DF>>
HWY_INLINE void QDotKTile148BF16NotNative(
    DF df, const BF16* HWY_RESTRICT q, const uint32_t* HWY_RESTRICT q_offsets,
    size_t half_cols, const MatPtrT<KV_t>& k, size_t pos, VF& sum00, VF& sum01,
    VF& HWY_MAYBE_UNUSED sum10, VF& HWY_MAYBE_UNUSED sum11,
    VF& HWY_MAYBE_UNUSED sum20, VF& HWY_MAYBE_UNUSED sum21,
    VF& HWY_MAYBE_UNUSED sum30, VF& HWY_MAYBE_UNUSED sum31,
    VF& HWY_MAYBE_UNUSED sum40, VF& HWY_MAYBE_UNUSED sum41,
    VF& HWY_MAYBE_UNUSED sum50, VF& HWY_MAYBE_UNUSED sum51,
    VF& HWY_MAYBE_UNUSED sum60, VF& HWY_MAYBE_UNUSED sum61,
    VF& HWY_MAYBE_UNUSED sum70, VF& HWY_MAYBE_UNUSED sum71) {
  ZeroResults<kVTileSize>(df, sum00, sum10, sum20, sum30, sum40, sum50, sum60,
                          sum70);
  ZeroResults<kVTileSize>(df, sum01, sum11, sum21, sum31, sum41, sum51, sum61,
                          sum71);
  using DBF = hn::ScalableTag<BF16>;
  const DBF dbf;
  using VBF = hn::Vec<DBF>;
  const size_t kNF = hn::Lanes(df);
  const float* HWY_RESTRICT q_base[kVTileSize];
  for (size_t i = 0; i < kVTileSize; ++i) {
    q_base[i] = reinterpret_cast<const float*>(q + q_offsets[i]);
  }
  const BF16* HWY_RESTRICT k_base = k.Row(pos / (2 * kNF));
  for (size_t i = 0; i < half_cols; ++i, k_base += kNF * 4) {
    VBF kvec0 = hn::LoadU(dbf, k_base);
    VBF kvec1 = hn::LoadU(dbf, k_base + kNF * 2);
    VBF q0 = hn::BitCast(dbf, hn::Set(df, q_base[0][i]));
    VF k0_even = hn::PromoteEvenTo(df, kvec0);
    VF k0_odd = hn::PromoteOddTo(df, kvec0);
    VF k1_even = hn::PromoteEvenTo(df, kvec1);
    VF k1_odd = hn::PromoteOddTo(df, kvec1);
    VF q0_even = hn::PromoteEvenTo(df, q0);
    sum00 = hn::MulAdd(q0_even, k0_even, sum00);
    sum01 = hn::MulAdd(q0_even, k1_even, sum01);
    VF q0_odd = hn::PromoteOddTo(df, q0);
    sum00 = hn::MulAdd(q0_odd, k0_odd, sum00);
    sum01 = hn::MulAdd(q0_odd, k1_odd, sum01);
    if constexpr (kVTileSize >= 4) {
      VBF q1 = hn::BitCast(dbf, hn::Set(df, q_base[1][i]));
      VF q1_even = hn::PromoteEvenTo(df, q1);
      sum10 = hn::MulAdd(q1_even, k0_even, sum10);
      sum11 = hn::MulAdd(q1_even, k1_even, sum11);
      VF q1_odd = hn::PromoteOddTo(df, q1);
      sum10 = hn::MulAdd(q1_odd, k0_odd, sum10);
      sum11 = hn::MulAdd(q1_odd, k1_odd, sum11);
      VBF q2 = hn::BitCast(dbf, hn::Set(df, q_base[2][i]));
      VF q2_even = hn::PromoteEvenTo(df, q2);
      sum20 = hn::MulAdd(q2_even, k0_even, sum20);
      sum21 = hn::MulAdd(q2_even, k1_even, sum21);
      VF q2_odd = hn::PromoteOddTo(df, q2);
      sum20 = hn::MulAdd(q2_odd, k0_odd, sum20);
      sum21 = hn::MulAdd(q2_odd, k1_odd, sum21);
      VBF q3 = hn::BitCast(dbf, hn::Set(df, q_base[3][i]));
      VF q3_even = hn::PromoteEvenTo(df, q3);
      sum30 = hn::MulAdd(q3_even, k0_even, sum30);
      sum31 = hn::MulAdd(q3_even, k1_even, sum31);
      VF q3_odd = hn::PromoteOddTo(df, q3);
      sum30 = hn::MulAdd(q3_odd, k0_odd, sum30);
      sum31 = hn::MulAdd(q3_odd, k1_odd, sum31);
    }
    if constexpr (kVTileSize >= 8) {
      VBF q4 = hn::BitCast(dbf, hn::Set(df, q_base[4][i]));
      VF q4_even = hn::PromoteEvenTo(df, q4);
      sum40 = hn::MulAdd(q4_even, k0_even, sum40);
      sum41 = hn::MulAdd(q4_even, k1_even, sum41);
      VF q4_odd = hn::PromoteOddTo(df, q4);
      sum40 = hn::MulAdd(q4_odd, k0_odd, sum40);
      sum41 = hn::MulAdd(q4_odd, k1_odd, sum41);
      VBF q5 = hn::BitCast(dbf, hn::Set(df, q_base[5][i]));
      VF q5_even = hn::PromoteEvenTo(df, q5);
      sum50 = hn::MulAdd(q5_even, k0_even, sum50);
      sum51 = hn::MulAdd(q5_even, k1_even, sum51);
      VF q5_odd = hn::PromoteOddTo(df, q5);
      sum50 = hn::MulAdd(q5_odd, k0_odd, sum50);
      sum51 = hn::MulAdd(q5_odd, k1_odd, sum51);
      VBF q6 = hn::BitCast(dbf, hn::Set(df, q_base[6][i]));
      VF q6_even = hn::PromoteEvenTo(df, q6);
      sum60 = hn::MulAdd(q6_even, k0_even, sum60);
      sum61 = hn::MulAdd(q6_even, k1_even, sum61);
      VF q6_odd = hn::PromoteOddTo(df, q6);
      sum60 = hn::MulAdd(q6_odd, k0_odd, sum60);
      sum61 = hn::MulAdd(q6_odd, k1_odd, sum61);
      VBF q7 = hn::BitCast(dbf, hn::Set(df, q_base[7][i]));
      VF q7_even = hn::PromoteEvenTo(df, q7);
      sum70 = hn::MulAdd(q7_even, k0_even, sum70);
      sum71 = hn::MulAdd(q7_even, k1_even, sum71);
      VF q7_odd = hn::PromoteOddTo(df, q7);
      sum70 = hn::MulAdd(q7_odd, k0_odd, sum70);
      sum71 = hn::MulAdd(q7_odd, k1_odd, sum71);
    }
  }
}

// Returns a tile of 1, 4 or 8 Q rows by 2NF K Q.K dot products, in float32.
// K is always pre-transposed to shape:
// [seq_len / 2kNF, layers * kv_heads * qkv_dim/2 * 2kNF * 2], where the /2, *2
// represents that pairs of qkv_dim elements are kept together to make best use
// of BF16 dot product instructions.
// Note that this is optimized for the case where q and k are bf16, and there is
// a native_bf16 instruction.
template <size_t kVTileSize, class DF, class VF = hn::Vec<DF>>
HWY_INLINE void QDotKTile148BF16Native(
    DF df, const BF16* HWY_RESTRICT q, const uint32_t* HWY_RESTRICT q_offsets,
    size_t half_cols, const MatPtrT<KV_t>& k, size_t pos, VF& sum00, VF& sum01,
    VF& HWY_MAYBE_UNUSED sum10, VF& HWY_MAYBE_UNUSED sum11,
    VF& HWY_MAYBE_UNUSED sum20, VF& HWY_MAYBE_UNUSED sum21,
    VF& HWY_MAYBE_UNUSED sum30, VF& HWY_MAYBE_UNUSED sum31,
    VF& HWY_MAYBE_UNUSED sum40, VF& HWY_MAYBE_UNUSED sum41,
    VF& HWY_MAYBE_UNUSED sum50, VF& HWY_MAYBE_UNUSED sum51,
    VF& HWY_MAYBE_UNUSED sum60, VF& HWY_MAYBE_UNUSED sum61,
    VF& HWY_MAYBE_UNUSED sum70, VF& HWY_MAYBE_UNUSED sum71) {
  ZeroResults<kVTileSize>(df, sum00, sum10, sum20, sum30, sum40, sum50, sum60,
                          sum70);
  ZeroResults<kVTileSize>(df, sum01, sum11, sum21, sum31, sum41, sum51, sum61,
                          sum71);
  VF unused_sum1 = hn::Zero(df);
  using DBF = hn::ScalableTag<BF16>;
  const DBF dbf;
  using VBF = hn::Vec<DBF>;
  const size_t kNF = hn::Lanes(df);
  const float* HWY_RESTRICT q_base[kVTileSize];
  for (size_t i = 0; i < kVTileSize; ++i) {
    q_base[i] = reinterpret_cast<const float*>(q + q_offsets[i]);
  }
  const BF16* HWY_RESTRICT k_base = k.Row(pos / (2 * kNF));
  for (size_t i = 0; i < half_cols; ++i, k_base += kNF * 4) {
    VBF k0_vec = hn::LoadU(dbf, k_base);
    VBF k1_vec = hn::LoadU(dbf, k_base + kNF * 2);
    VBF q0 = hn::BitCast(dbf, hn::Set(df, q_base[0][i]));
    sum00 = hn::ReorderWidenMulAccumulate(df, q0, k0_vec, sum00, unused_sum1);
    sum01 = hn::ReorderWidenMulAccumulate(df, q0, k1_vec, sum01, unused_sum1);
    if constexpr (kVTileSize >= 4) {
      VBF q1 = hn::BitCast(dbf, hn::Set(df, q_base[1][i]));
      sum10 = hn::ReorderWidenMulAccumulate(df, q1, k0_vec, sum10, unused_sum1);
      sum11 = hn::ReorderWidenMulAccumulate(df, q1, k1_vec, sum11, unused_sum1);
      VBF q2 = hn::BitCast(dbf, hn::Set(df, q_base[2][i]));
      sum20 = hn::ReorderWidenMulAccumulate(df, q2, k0_vec, sum20, unused_sum1);
      sum21 = hn::ReorderWidenMulAccumulate(df, q2, k1_vec, sum21, unused_sum1);
      VBF q3 = hn::BitCast(dbf, hn::Set(df, q_base[3][i]));
      sum30 = hn::ReorderWidenMulAccumulate(df, q3, k0_vec, sum30, unused_sum1);
      sum31 = hn::ReorderWidenMulAccumulate(df, q3, k1_vec, sum31, unused_sum1);
    }
    if constexpr (kVTileSize >= 8) {
      VBF q4 = hn::BitCast(dbf, hn::Set(df, q_base[4][i]));
      sum40 = hn::ReorderWidenMulAccumulate(df, q4, k0_vec, sum40, unused_sum1);
      sum41 = hn::ReorderWidenMulAccumulate(df, q4, k1_vec, sum41, unused_sum1);
      VBF q5 = hn::BitCast(dbf, hn::Set(df, q_base[5][i]));
      sum50 = hn::ReorderWidenMulAccumulate(df, q5, k0_vec, sum50, unused_sum1);
      sum51 = hn::ReorderWidenMulAccumulate(df, q5, k1_vec, sum51, unused_sum1);
      VBF q6 = hn::BitCast(dbf, hn::Set(df, q_base[6][i]));
      sum60 = hn::ReorderWidenMulAccumulate(df, q6, k0_vec, sum60, unused_sum1);
      sum61 = hn::ReorderWidenMulAccumulate(df, q6, k1_vec, sum61, unused_sum1);
      VBF q7 = hn::BitCast(dbf, hn::Set(df, q_base[7][i]));
      sum70 = hn::ReorderWidenMulAccumulate(df, q7, k0_vec, sum70, unused_sum1);
      sum71 = hn::ReorderWidenMulAccumulate(df, q7, k1_vec, sum71, unused_sum1);
    }
  }
}

// Handles NF v rows of flash attention for NF q.k dot products from one q row.
// Automatically handles masking for causal attention and different start_pos
// and last_pos values.
template <class DF, class VF = hn::Vec<DF>>
HWY_INLINE float SingleFlashAttentionRowVector(DF df, size_t start_pos,
                                               size_t pos, size_t last_pos,
                                               VF& x, float& old_max,
                                               float& old_d) {
  if (pos < start_pos) {
    size_t mask_size = start_pos - pos;
    const VF neg_inf = hn::Neg(hn::Inf(df));
    x = hn::IfThenElse(hn::FirstN(df, mask_size), neg_inf, x);
  }
  if (pos + hn::Lanes(df) > last_pos) {
    size_t mask_size = pos <= last_pos ? last_pos + 1 - pos : 0;
    const VF neg_inf = hn::Neg(hn::Inf(df));
    x = hn::IfThenElse(hn::FirstN(df, mask_size), x, neg_inf);
  }
  float m = hn::ReduceMax(df, x);
  m = std::max(m, old_max);
  x = hn::FastExpMinusOrZero(df, hn::Sub(x, hn::Set(df, m)));
  float scale = old_d * std::exp(old_max - m);
  old_d = hn::ReduceSum(df, x) + scale;
  old_max = m;
  if (old_d > 0.0f) {
    const float one_over_d = 1.0f / old_d;
    scale *= one_over_d;
    x = hn::Mul(x, hn::Set(df, one_over_d));
  } else {
    scale = 0.0f;
    x = hn::Zero(df);
  }
  return scale;
}

// Handles 2NF v rows of flash attention for 2NF q.k dot products from 1 q row.
// Automatically handles masking for causal attention and different start_pos
// and last_pos values.
template <class DF, class VF = hn::Vec<DF>>
HWY_INLINE float DoubleFlashAttentionRowVector(DF df, size_t start_pos,
                                               size_t pos, size_t last_pos,
                                               VF& x0, VF& x1, float& old_max,
                                               float& old_d) {
  const size_t kNF = hn::Lanes(df);
  const VF neg_inf = hn::Neg(hn::Inf(df));
  if (pos < start_pos) {
    if (pos + kNF <= start_pos) {
      x0 = neg_inf;
      size_t mask_size = start_pos - (pos + kNF);
      x1 = hn::IfThenElse(hn::FirstN(df, mask_size), neg_inf, x1);
    } else {
      size_t mask_size = start_pos - pos;
      x0 = hn::IfThenElse(hn::FirstN(df, mask_size), neg_inf, x0);
    }
  }
  if (pos + 2 * kNF > last_pos) {
    if (pos + kNF > last_pos) {
      size_t mask_size = pos <= last_pos ? last_pos + 1 - pos : 0;
      x0 = hn::IfThenElse(hn::FirstN(df, mask_size), x0, neg_inf);
      x1 = neg_inf;
    } else {
      size_t mask_size = last_pos + 1 - (pos + kNF);
      x1 = hn::IfThenElse(hn::FirstN(df, mask_size), x1, neg_inf);
    }
  }
  VF x_max = hn::Max(x0, x1);
  float m = hn::ReduceMax(df, x_max);
  m = std::max(m, old_max);
  VF m_vec = hn::Set(df, m);
  x0 = hn::FastExpMinusOrZero(df, hn::Sub(x0, m_vec));
  x1 = hn::FastExpMinusOrZero(df, hn::Sub(x1, m_vec));
  float scale = old_d * std::exp(old_max - m);
  VF x_sum = hn::Add(x0, x1);
  old_d = hn::ReduceSum(df, x_sum) + scale;
  old_max = m;
  if (old_d > 0.0f) {
    const float one_over_d = 1.0f / old_d;
    scale *= one_over_d;
    VF one_over_d_vec = hn::Set(df, one_over_d);
    x0 = hn::Mul(x0, one_over_d_vec);
    x1 = hn::Mul(x1, one_over_d_vec);
  } else {
    scale = 0.0f;
    x0 = hn::Zero(df);
    x1 = hn::Zero(df);
  }
  return scale;
}

template <int kNumQueries, class DF, class VF = hn::Vec<DF>>
static HWY_INLINE void QDotKTilexVNNI(
    DF df, const int8_t* HWY_RESTRICT q_base,
    const int8_t* HWY_RESTRICT k_transposed_tile, size_t qkv_dim,
    const int32_t* HWY_RESTRICT k_sums, VF& sum0_p0, VF& sum0_p1, VF& sum1_p0,
    VF& sum1_p1, VF& sum2_p0, VF& sum2_p1, VF& sum3_p0, VF& sum3_p1,
    VF& sum4_p0, VF& sum4_p1, VF& sum5_p0, VF& sum5_p1, VF& sum6_p0,
    VF& sum6_p1, VF& sum7_p0, VF& sum7_p1) {
  using DI32 = hn::Repartition<int32_t, DF>;
  const DI32 di32;
  using VI32 = hn::Vec<DI32>;
  using DI8 = hn::Repartition<int8_t, DI32>;
  const DI8 di8;
  using DU8 = hn::Repartition<uint8_t, DI32>;
  const DU8 du8;
  constexpr size_t kTileSize = gcpp::KVCache::kTileSize;

  HWY_DASSERT(kNumQueries <= 8);

  VI32 isum0_p0 = hn::Zero(di32), isum0_p1 = hn::Zero(di32);
  VI32 isum1_p0 = hn::Zero(di32), isum1_p1 = hn::Zero(di32);
  VI32 isum2_p0 = hn::Zero(di32), isum2_p1 = hn::Zero(di32);
  VI32 isum3_p0 = hn::Zero(di32), isum3_p1 = hn::Zero(di32);
  VI32 isum4_p0 = hn::Zero(di32), isum4_p1 = hn::Zero(di32);
  VI32 isum5_p0 = hn::Zero(di32), isum5_p1 = hn::Zero(di32);
  VI32 isum6_p0 = hn::Zero(di32), isum6_p1 = hn::Zero(di32);
  VI32 isum7_p0 = hn::Zero(di32), isum7_p1 = hn::Zero(di32);

  const int32_t* q_base_i32 = HWY_RCAST_ALIGNED(const int32_t*, q_base);
  const size_t q_stride = qkv_dim / 4;

  for (size_t g = 0; g < qkv_dim / 4; g++) {
    const int8_t* k_ptr = k_transposed_tile + g * kTileSize * 4;
    auto k_vec_p0 = hn::LoadU(di8, k_ptr);
    auto k_vec_p1 = hn::LoadU(di8, k_ptr + hn::Lanes(di8));

    auto accumulate = [&](int32_t q_val, VI32& sum_p0, VI32& sum_p1) HWY_ATTR {
      auto q_vec = hn::BitCast(du8, hn::Set(di32, q_val));

      sum_p0 = hn::SumOfMulQuadAccumulate(di32, q_vec, k_vec_p0, sum_p0);
      sum_p1 = hn::SumOfMulQuadAccumulate(di32, q_vec, k_vec_p1, sum_p1);
    };

    accumulate(q_base_i32[g], isum0_p0, isum0_p1);
    if constexpr (kNumQueries >= 2) {
      accumulate(q_base_i32[q_stride + g], isum1_p0, isum1_p1);
    }
    if constexpr (kNumQueries >= 3) {
      accumulate(q_base_i32[2 * q_stride + g], isum2_p0, isum2_p1);
    }
    if constexpr (kNumQueries >= 4) {
      accumulate(q_base_i32[3 * q_stride + g], isum3_p0, isum3_p1);
    }
    if constexpr (kNumQueries >= 5) {
      accumulate(q_base_i32[4 * q_stride + g], isum4_p0, isum4_p1);
    }
    if constexpr (kNumQueries >= 6) {
      accumulate(q_base_i32[5 * q_stride + g], isum5_p0, isum5_p1);
    }
    if constexpr (kNumQueries >= 7) {
      accumulate(q_base_i32[6 * q_stride + g], isum6_p0, isum6_p1);
    }
    if constexpr (kNumQueries >= 8) {
      accumulate(q_base_i32[7 * q_stride + g], isum7_p0, isum7_p1);
    }
  }

  auto apply_correction = [&](const int32_t* k_sums_ptr, VI32& isum0,
                              VI32& isum1, VI32& isum2, VI32& isum3,
                              VI32& isum4, VI32& isum5, VI32& isum6,
                              VI32& isum7) HWY_ATTR {
    auto k_sums_vec = hn::LoadU(di32, k_sums_ptr);
    auto correction = hn::ShiftLeft<7>(k_sums_vec);
    isum0 = hn::Sub(isum0, correction);
    if constexpr (kNumQueries >= 2) isum1 = hn::Sub(isum1, correction);
    if constexpr (kNumQueries >= 3) isum2 = hn::Sub(isum2, correction);
    if constexpr (kNumQueries >= 4) isum3 = hn::Sub(isum3, correction);
    if constexpr (kNumQueries >= 5) isum4 = hn::Sub(isum4, correction);
    if constexpr (kNumQueries >= 6) isum5 = hn::Sub(isum5, correction);
    if constexpr (kNumQueries >= 7) isum6 = hn::Sub(isum6, correction);
    if constexpr (kNumQueries >= 8) isum7 = hn::Sub(isum7, correction);
  };

  apply_correction(k_sums, isum0_p0, isum1_p0, isum2_p0, isum3_p0, isum4_p0,
                   isum5_p0, isum6_p0, isum7_p0);
  apply_correction(k_sums + hn::Lanes(df), isum0_p1, isum1_p1, isum2_p1,
                   isum3_p1, isum4_p1, isum5_p1, isum6_p1, isum7_p1);

  sum0_p0 = hn::ConvertTo(df, isum0_p0);
  sum0_p1 = hn::ConvertTo(df, isum0_p1);
  if constexpr (kNumQueries >= 2) {
    sum1_p0 = hn::ConvertTo(df, isum1_p0);
    sum1_p1 = hn::ConvertTo(df, isum1_p1);
  }
  if constexpr (kNumQueries >= 3) {
    sum2_p0 = hn::ConvertTo(df, isum2_p0);
    sum2_p1 = hn::ConvertTo(df, isum2_p1);
  }
  if constexpr (kNumQueries >= 4) {
    sum3_p0 = hn::ConvertTo(df, isum3_p0);
    sum3_p1 = hn::ConvertTo(df, isum3_p1);
  }
  if constexpr (kNumQueries >= 5) {
    sum4_p0 = hn::ConvertTo(df, isum4_p0);
    sum4_p1 = hn::ConvertTo(df, isum4_p1);
  }
  if constexpr (kNumQueries >= 6) {
    sum5_p0 = hn::ConvertTo(df, isum5_p0);
    sum5_p1 = hn::ConvertTo(df, isum5_p1);
  }
  if constexpr (kNumQueries >= 7) {
    sum6_p0 = hn::ConvertTo(df, isum6_p0);
    sum6_p1 = hn::ConvertTo(df, isum6_p1);
  }
  if constexpr (kNumQueries >= 8) {
    sum7_p0 = hn::ConvertTo(df, isum7_p0);
    sum7_p1 = hn::ConvertTo(df, isum7_p1);
  }
}

template <int N, class DF, class VF = hn::Vec<DF>>
HWY_INLINE HWY_MAYBE_UNUSED void MulByConstAndAddTileVNNI(
    DF df, const float* HWY_RESTRICT scales_old, size_t actual_steps,
    const uint8_t* HWY_RESTRICT step_cs_u8,
    const int8_t* const* HWY_RESTRICT step_v_tiles, MatPtrT<float>& out,
    const float* const* HWY_RESTRICT step_q_scales_s) {
  static_assert(N <= 8);
  namespace hn = hwy::HWY_NAMESPACE;
  const size_t qkv_dim = out.Cols();
  constexpr size_t kMaxLanes = hn::MaxLanes(df);
  HWY_LANES_CONSTEXPR size_t NF = hn::Lanes(df);

  using DI32 = hn::Repartition<int32_t, DF>;
  const DI32 di32;
  using VI32 = hn::Vec<DI32>;
  using DI8 = hn::Repartition<int8_t, DI32>;
  const DI8 di8;
  using DU8 = hn::Repartition<uint8_t, DI32>;
  const DU8 du8;

  size_t i = 0;
  HWY_DASSERT(qkv_dim % (NF * 2) == 0);
  while (i + 2 * NF <= qkv_dim) {
    VI32 acc0_0 = hn::Zero(di32), acc0_1 = hn::Zero(di32);
    VI32 acc1_0 = hn::Zero(di32), acc1_1 = hn::Zero(di32);
    VI32 acc2_0 = hn::Zero(di32), acc2_1 = hn::Zero(di32);
    VI32 acc3_0 = hn::Zero(di32), acc3_1 = hn::Zero(di32);
    VI32 acc4_0 = hn::Zero(di32), acc4_1 = hn::Zero(di32);
    VI32 acc5_0 = hn::Zero(di32), acc5_1 = hn::Zero(di32);
    VI32 acc6_0 = hn::Zero(di32), acc6_1 = hn::Zero(di32);
    VI32 acc7_0 = hn::Zero(di32), acc7_1 = hn::Zero(di32);

    for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
      const uint8_t* cs_u8 = step_cs_u8 + step_idx * (N * 2 * kMaxLanes);
      const int8_t* v_tile = step_v_tiles[step_idx];

      for (size_t g = 0; g < (NF * 2) / 4; ++g) {
        const int8_t* v_ptr0 = v_tile + g * qkv_dim * 4 + i * 4;
        auto v_vec0 = hn::LoadU(di8, v_ptr0);

        const int8_t* v_ptr1 = v_tile + g * qkv_dim * 4 + (i + NF) * 4;
        auto v_vec1 = hn::LoadU(di8, v_ptr1);

        auto mul_acc = [&](int j, VI32& a0, VI32& a1) HWY_ATTR {
          const uint8_t* cs_u8_j = cs_u8 + j * 2 * kMaxLanes;
          const uint32_t& s_32 =
              *HWY_RCAST_ALIGNED(const uint32_t*, cs_u8_j + 4 * g);
          auto s_vec =
              hn::BitCast(du8, hn::Set(di32, static_cast<int32_t>(s_32)));

          a0 = hn::SumOfMulQuadAccumulate(di32, s_vec, v_vec0, a0);
          a1 = hn::SumOfMulQuadAccumulate(di32, s_vec, v_vec1, a1);
        };

        mul_acc(0, acc0_0, acc0_1);
        if constexpr (N >= 2) mul_acc(1, acc1_0, acc1_1);
        if constexpr (N >= 3) mul_acc(2, acc2_0, acc2_1);
        if constexpr (N >= 4) mul_acc(3, acc3_0, acc3_1);
        if constexpr (N >= 5) mul_acc(4, acc4_0, acc4_1);
        if constexpr (N >= 6) mul_acc(5, acc5_0, acc5_1);
        if constexpr (N >= 7) mul_acc(6, acc6_0, acc6_1);
        if constexpr (N >= 8) mul_acc(7, acc7_0, acc7_1);
      }
    }

    const float* q_scales_s = step_q_scales_s[0];
    auto convert_and_add = [&](int j, VI32& a0, VI32& a1, VF& o0, VF& o1)
                               HWY_ATTR {
                                 VF f0 = hn::ConvertTo(df, a0);
                                 VF f1 = hn::ConvertTo(df, a1);

                                 VF scale_new = hn::Set(df, q_scales_s[j]);
                                 o0 = hn::MulAdd(f0, scale_new, o0);
                                 o1 = hn::MulAdd(f1, scale_new, o1);
                               };

    VF out0_0, out1_0, out2_0, out3_0, out4_0, out5_0, out6_0, out7_0;
    VF out0_1, out1_1, out2_1, out3_1, out4_1, out5_1, out6_1, out7_1;
    LoadAndMulUpTo8Times2<N>(df, out, i, scales_old, out0_0, out0_1, out1_0,
                             out1_1, out2_0, out2_1, out3_0, out3_1, out4_0,
                             out4_1, out5_0, out5_1, out6_0, out6_1, out7_0,
                             out7_1);

    convert_and_add(0, acc0_0, acc0_1, out0_0, out0_1);
    if constexpr (N >= 2) convert_and_add(1, acc1_0, acc1_1, out1_0, out1_1);
    if constexpr (N >= 3) convert_and_add(2, acc2_0, acc2_1, out2_0, out2_1);
    if constexpr (N >= 4) convert_and_add(3, acc3_0, acc3_1, out3_0, out3_1);
    if constexpr (N >= 5) convert_and_add(4, acc4_0, acc4_1, out4_0, out4_1);
    if constexpr (N >= 6) convert_and_add(5, acc5_0, acc5_1, out5_0, out5_1);
    if constexpr (N >= 7) convert_and_add(6, acc6_0, acc6_1, out6_0, out6_1);
    if constexpr (N >= 8) convert_and_add(7, acc7_0, acc7_1, out7_0, out7_1);

    StoreUpTo8Times2<N>(df, out, i, out0_0, out0_1, out1_0, out1_1, out2_0,
                        out2_1, out3_0, out3_1, out4_0, out4_1, out5_0, out5_1,
                        out6_0, out6_1, out7_0, out7_1);
    i += 2 * NF;
  }
}

template <int kNumQueries, typename Q_T, class DQ_T, class VQ_T = hn::Vec<DQ_T>,
          typename T>
static HWY_INLINE void QDotKTilexUpTo8TransposedKDoubleWidth(
    DQ_T df, const Q_T* HWY_RESTRICT q_base,
    const T* HWY_RESTRICT k_transposed_tile, size_t qkv_dim, VQ_T& sum0_p0,
    VQ_T& sum0_p1, VQ_T& sum1_p0, VQ_T& sum1_p1, VQ_T& sum2_p0, VQ_T& sum2_p1,
    VQ_T& sum3_p0, VQ_T& sum3_p1, VQ_T& sum4_p0, VQ_T& sum4_p1, VQ_T& sum5_p0,
    VQ_T& sum5_p1, VQ_T& sum6_p0, VQ_T& sum6_p1, VQ_T& sum7_p0, VQ_T& sum7_p1) {
  const PackedSpan<const T> k_transposed_span =
      MakeConstSpan(k_transposed_tile, gcpp::KVCache::kTileSize * qkv_dim);
  HWY_DASSERT(kNumQueries <= 8);
  HWY_DASSERT(gcpp::KVCache::kTileSize >=
              hn::Lanes(df) * 2);  // So we can decompress 2 lanes at a time.
  auto zero_init = [&](VQ_T& s0, VQ_T& s1) HWY_ATTR {
    s0 = hn::Zero(df);
    s1 = hn::Zero(df);
  };
  zero_init(sum0_p0, sum0_p1);
  if constexpr (kNumQueries >= 2) zero_init(sum1_p0, sum1_p1);
  if constexpr (kNumQueries >= 3) zero_init(sum2_p0, sum2_p1);
  if constexpr (kNumQueries >= 4) zero_init(sum3_p0, sum3_p1);
  if constexpr (kNumQueries >= 5) zero_init(sum4_p0, sum4_p1);
  if constexpr (kNumQueries >= 6) zero_init(sum5_p0, sum5_p1);
  if constexpr (kNumQueries >= 7) zero_init(sum6_p0, sum6_p1);
  if constexpr (kNumQueries >= 8) zero_init(sum7_p0, sum7_p1);

  for (size_t i = 0; i < qkv_dim; ++i) {
    VQ_T k_vec1, k_vec2;
    if constexpr (HWY_TARGET == HWY_AVX2) {
      hwy::Prefetch(k_transposed_span.ptr +
                    (i + 20) * gcpp::KVCache::kTileSize);
    }
    Decompress2(df, k_transposed_span, i * gcpp::KVCache::kTileSize, k_vec1,
                k_vec2);
    auto mul_add = [&](VQ_T& sum_p0, VQ_T& sum_p1, size_t q_idx) HWY_ATTR {
      float q_scalar;
      std::memcpy(&q_scalar, &q_base[q_idx * qkv_dim + i], sizeof(float));
      auto q_val = hn::Set(df, q_scalar);
      sum_p0 = hn::MulAdd(k_vec1, q_val, sum_p0);
      sum_p1 = hn::MulAdd(k_vec2, q_val, sum_p1);
    };

    mul_add(sum0_p0, sum0_p1, 0);
    if constexpr (kNumQueries >= 2) {
      mul_add(sum1_p0, sum1_p1, 1);
    }
    if constexpr (kNumQueries >= 3) {
      mul_add(sum2_p0, sum2_p1, 2);
    }
    if constexpr (kNumQueries >= 4) {
      mul_add(sum3_p0, sum3_p1, 3);
    }
    if constexpr (kNumQueries >= 5) {
      mul_add(sum4_p0, sum4_p1, 4);
    }
    if constexpr (kNumQueries >= 6) {
      mul_add(sum5_p0, sum5_p1, 5);
    }
    if constexpr (kNumQueries >= 7) {
      mul_add(sum6_p0, sum6_p1, 6);
    }
    if constexpr (kNumQueries >= 8) {
      mul_add(sum7_p0, sum7_p1, 7);
    }
  }
}

template <int kNumQueries, class DF, class VF = hn::Vec<DF>>
static HWY_INLINE void QDotKTilexUpTo8TransposedKDoubleWidthInt16(
    DF df, const int16_t* HWY_RESTRICT q_base,
    const int8_t* HWY_RESTRICT k_transposed_tile, size_t qkv_dim, VF& sum0_p0,
    VF& sum0_p1, VF& sum1_p0, VF& sum1_p1, VF& sum2_p0, VF& sum2_p1,
    VF& sum3_p0, VF& sum3_p1, VF& sum4_p0, VF& sum4_p1, VF& sum5_p0,
    VF& sum5_p1, VF& sum6_p0, VF& sum6_p1, VF& sum7_p0, VF& sum7_p1) {
  using DI16 = hn::Repartition<int16_t, DF>;
  const DI16 di16;
  using VI16 = hn::Vec<DI16>;
  using DI32 = hn::Repartition<int32_t, DF>;
  const DI32 di32;
  using VI32 = hn::Vec<DI32>;
  HWY_DASSERT(hn::Lanes(di16) <= gcpp::KVCache::kTileSize);
  HWY_DASSERT(kNumQueries <= 8);
  HWY_DASSERT(gcpp::KVCache::kTileSize >= hn::Lanes(df) * 2);

  VI32 isum0_p0 = hn::Zero(di32);
  VI32 isum0_p1 = hn::Zero(di32);
  VI32 isum1_p0 = hn::Zero(di32), isum1_p1 = hn::Zero(di32);
  VI32 isum2_p0 = hn::Zero(di32), isum2_p1 = hn::Zero(di32);
  VI32 isum3_p0 = hn::Zero(di32), isum3_p1 = hn::Zero(di32);
  VI32 isum4_p0 = hn::Zero(di32), isum4_p1 = hn::Zero(di32);
  VI32 isum5_p0 = hn::Zero(di32), isum5_p1 = hn::Zero(di32);
  VI32 isum6_p0 = hn::Zero(di32), isum6_p1 = hn::Zero(di32);
  VI32 isum7_p0 = hn::Zero(di32), isum7_p1 = hn::Zero(di32);
  VI32 isum0_odd_p0 = hn::Zero(di32), isum0_odd_p1 = hn::Zero(di32);
  VI32 isum1_odd_p0 = hn::Zero(di32), isum1_odd_p1 = hn::Zero(di32);
  VI32 isum2_odd_p0 = hn::Zero(di32), isum2_odd_p1 = hn::Zero(di32);
  VI32 isum3_odd_p0 = hn::Zero(di32), isum3_odd_p1 = hn::Zero(di32);
  VI32 isum4_odd_p0 = hn::Zero(di32), isum4_odd_p1 = hn::Zero(di32);
  VI32 isum5_odd_p0 = hn::Zero(di32), isum5_odd_p1 = hn::Zero(di32);
  VI32 isum6_odd_p0 = hn::Zero(di32), isum6_odd_p1 = hn::Zero(di32);
  VI32 isum7_odd_p0 = hn::Zero(di32), isum7_odd_p1 = hn::Zero(di32);

  const int32_t* q_base_i32 = HWY_RCAST_ALIGNED(const int32_t*, q_base);
  const size_t q_stride = qkv_dim / 2;

  const hn::Repartition<int8_t, DI16> di8;
  const hn::Half<decltype(di8)> di8_half;
  for (size_t i = 0; i < qkv_dim / 2; i++) {
    auto k_dim0 = hn::LoadU(
        di8_half, k_transposed_tile + (i * 2) * gcpp::KVCache::kTileSize);
    auto k_dim1 = hn::LoadU(di8_half, k_transposed_tile +
                                          (i * 2) * gcpp::KVCache::kTileSize +
                                          hn::Lanes(di8_half));
    auto k_vec1 = hn::PromoteTo(di16, k_dim0);
    auto k_vec2 = hn::PromoteTo(di16, k_dim1);

    auto accumulate = [&](int32_t q_val, VI32& sum_p0, VI32& sum_p1,
                          VI32& sum_odd_p0, VI32& sum_odd_p1) HWY_ATTR {
      VI16 q_vec = hn::BitCast(di16, hn::Set(di32, q_val));
      sum_p0 = hn::ReorderWidenMulAccumulate(di32, k_vec1, q_vec, sum_p0,
                                             sum_odd_p0);
      sum_p1 = hn::ReorderWidenMulAccumulate(di32, k_vec2, q_vec, sum_p1,
                                             sum_odd_p1);
    };

    accumulate(q_base_i32[i], isum0_p0, isum0_p1, isum0_odd_p0, isum0_odd_p1);
    if constexpr (kNumQueries >= 2) {
      accumulate(q_base_i32[q_stride + i], isum1_p0, isum1_p1, isum1_odd_p0,
                 isum1_odd_p1);
    }
    if constexpr (kNumQueries >= 3) {
      accumulate(q_base_i32[2 * q_stride + i], isum2_p0, isum2_p1, isum2_odd_p0,
                 isum2_odd_p1);
    }
    if constexpr (kNumQueries >= 4) {
      accumulate(q_base_i32[3 * q_stride + i], isum3_p0, isum3_p1, isum3_odd_p0,
                 isum3_odd_p1);
    }
    if constexpr (kNumQueries >= 5) {
      accumulate(q_base_i32[4 * q_stride + i], isum4_p0, isum4_p1, isum4_odd_p0,
                 isum4_odd_p1);
    }
    if constexpr (kNumQueries >= 6) {
      accumulate(q_base_i32[5 * q_stride + i], isum5_p0, isum5_p1, isum5_odd_p0,
                 isum5_odd_p1);
    }
    if constexpr (kNumQueries >= 7) {
      accumulate(q_base_i32[6 * q_stride + i], isum6_p0, isum6_p1, isum6_odd_p0,
                 isum6_odd_p1);
    }
    if constexpr (kNumQueries >= 8) {
      accumulate(q_base_i32[7 * q_stride + i], isum7_p0, isum7_p1, isum7_odd_p0,
                 isum7_odd_p1);
    }
  }

  auto convert_to_float = [&](const VI32& sum_p0, const VI32& sum_odd_p0,
                              const VI32& sum_p1, const VI32& sum_odd_p1,
                              VF& out_p0, VF& out_p1) HWY_ATTR {
    out_p0 = hn::ConvertTo(df, hn::RearrangeToOddPlusEven(sum_p0, sum_odd_p0));
    out_p1 = hn::ConvertTo(df, hn::RearrangeToOddPlusEven(sum_p1, sum_odd_p1));
  };

  convert_to_float(isum0_p0, isum0_odd_p0, isum0_p1, isum0_odd_p1, sum0_p0,
                   sum0_p1);
  if constexpr (kNumQueries >= 2) {
    convert_to_float(isum1_p0, isum1_odd_p0, isum1_p1, isum1_odd_p1, sum1_p0,
                     sum1_p1);
  }
  if constexpr (kNumQueries >= 3) {
    convert_to_float(isum2_p0, isum2_odd_p0, isum2_p1, isum2_odd_p1, sum2_p0,
                     sum2_p1);
  }
  if constexpr (kNumQueries >= 4) {
    convert_to_float(isum3_p0, isum3_odd_p0, isum3_p1, isum3_odd_p1, sum3_p0,
                     sum3_p1);
  }
  if constexpr (kNumQueries >= 5) {
    convert_to_float(isum4_p0, isum4_odd_p0, isum4_p1, isum4_odd_p1, sum4_p0,
                     sum4_p1);
  }
  if constexpr (kNumQueries >= 6) {
    convert_to_float(isum5_p0, isum5_odd_p0, isum5_p1, isum5_odd_p1, sum5_p0,
                     sum5_p1);
  }
  if constexpr (kNumQueries >= 7) {
    convert_to_float(isum6_p0, isum6_odd_p0, isum6_p1, isum6_odd_p1, sum6_p0,
                     sum6_p1);
  }
  if constexpr (kNumQueries >= 8) {
    convert_to_float(isum7_p0, isum7_odd_p0, isum7_p1, isum7_odd_p1, sum7_p0,
                     sum7_p1);
  }
}

template <int kNumQueries, class DF, class VF = hn::Vec<DF>, typename T>
static HWY_INLINE void QDotKTilexUpTo8TransposedKDoubleWidthBF16(
    DF df, const BF16* HWY_RESTRICT q_base,
    const T* HWY_RESTRICT k_transposed_tile, size_t qkv_dim, VF& sum0_p0,
    VF& sum0_p1, VF& sum1_p0, VF& sum1_p1, VF& sum2_p0, VF& sum2_p1,
    VF& sum3_p0, VF& sum3_p1, VF& sum4_p0, VF& sum4_p1, VF& sum5_p0,
    VF& sum5_p1, VF& sum6_p0, VF& sum6_p1, VF& sum7_p0, VF& sum7_p1) {
  using DBF = hn::Repartition<BF16, DF>;
  const DBF dbf;
  using VBF = hn::Vec<DBF>;
  const PackedSpan<const T> k_transposed_span =
      MakeConstSpan(k_transposed_tile, gcpp::KVCache::kTileSize * qkv_dim);
  [[maybe_unused]] HWY_LANES_CONSTEXPR size_t lanes_bf16 = hn::Lanes(dbf);
  HWY_DASSERT(hn::Lanes(dbf) <= gcpp::KVCache::kTileSize);
  HWY_DASSERT(kNumQueries <= 8);
  HWY_DASSERT(gcpp::KVCache::kTileSize >=
              hn::Lanes(df) * 2);  // So we can decompress 2 lanes at a time.
  auto zero_init = [&](VF& s0, VF& s1) HWY_ATTR {
    s0 = hn::Zero(df);
    s1 = hn::Zero(df);
  };
  zero_init(sum0_p0, sum0_p1);
  if constexpr (kNumQueries >= 2) zero_init(sum1_p0, sum1_p1);
  if constexpr (kNumQueries >= 3) zero_init(sum2_p0, sum2_p1);
  if constexpr (kNumQueries >= 4) zero_init(sum3_p0, sum3_p1);
  if constexpr (kNumQueries >= 5) zero_init(sum4_p0, sum4_p1);
  if constexpr (kNumQueries >= 6) zero_init(sum5_p0, sum5_p1);
  if constexpr (kNumQueries >= 7) zero_init(sum6_p0, sum6_p1);
  if constexpr (kNumQueries >= 8) zero_init(sum7_p0, sum7_p1);
  VF helper_sum0_p0 = hn::Zero(df), helper_sum0_p1 = hn::Zero(df);
  VF helper_sum1_p0 = hn::Zero(df), helper_sum1_p1 = hn::Zero(df);
  VF helper_sum2_p0 = hn::Zero(df), helper_sum2_p1 = hn::Zero(df);
  VF helper_sum3_p0 = hn::Zero(df), helper_sum3_p1 = hn::Zero(df);
  VF helper_sum4_p0 = hn::Zero(df), helper_sum4_p1 = hn::Zero(df);
  VF helper_sum5_p0 = hn::Zero(df), helper_sum5_p1 = hn::Zero(df);
  VF helper_sum6_p0 = hn::Zero(df), helper_sum6_p1 = hn::Zero(df);
  VF helper_sum7_p0 = hn::Zero(df), helper_sum7_p1 = hn::Zero(df);

  const float* q_base_f32 = HWY_RCAST_ALIGNED(const float*, q_base);
  const size_t q_stride = qkv_dim / 2;

  for (size_t i = 0; i < qkv_dim / 2; i++) {
    VBF k_vec1, k_vec2;
    Decompress2(dbf, k_transposed_span, i * 2 * gcpp::KVCache::kTileSize,
                k_vec1, k_vec2);

    auto mul_accumulate = [&](VF& sum_p0, VF& sum_p1, VF& helper_p0,
                              VF& helper_p1, size_t q_idx) HWY_ATTR {
      VBF q_val =
          hn::BitCast(dbf, hn::Set(df, q_base_f32[q_idx * q_stride + i]));
      sum_p0 =
          hn::ReorderWidenMulAccumulate(df, k_vec1, q_val, sum_p0, helper_p0);
      sum_p1 =
          hn::ReorderWidenMulAccumulate(df, k_vec2, q_val, sum_p1, helper_p1);
    };

    mul_accumulate(sum0_p0, sum0_p1, helper_sum0_p0, helper_sum0_p1, 0);
    if constexpr (kNumQueries >= 2) {
      mul_accumulate(sum1_p0, sum1_p1, helper_sum1_p0, helper_sum1_p1, 1);
    }
    if constexpr (kNumQueries >= 3) {
      mul_accumulate(sum2_p0, sum2_p1, helper_sum2_p0, helper_sum2_p1, 2);
    }
    if constexpr (kNumQueries >= 4) {
      mul_accumulate(sum3_p0, sum3_p1, helper_sum3_p0, helper_sum3_p1, 3);
    }
    if constexpr (kNumQueries >= 5) {
      mul_accumulate(sum4_p0, sum4_p1, helper_sum4_p0, helper_sum4_p1, 4);
    }
    if constexpr (kNumQueries >= 6) {
      mul_accumulate(sum5_p0, sum5_p1, helper_sum5_p0, helper_sum5_p1, 5);
    }
    if constexpr (kNumQueries >= 7) {
      mul_accumulate(sum6_p0, sum6_p1, helper_sum6_p0, helper_sum6_p1, 6);
    }
    if constexpr (kNumQueries >= 8) {
      mul_accumulate(sum7_p0, sum7_p1, helper_sum7_p0, helper_sum7_p1, 7);
    }
  }
#if HWY_NATIVE_DOT_BF16 == 0
  auto add_helper = [&](VF& s0, VF& s1, const VF& h0, const VF& h1) HWY_ATTR {
    s0 = hn::Add(s0, h0);
    s1 = hn::Add(s1, h1);
  };
  add_helper(sum0_p0, sum0_p1, helper_sum0_p0, helper_sum0_p1);
  if constexpr (kNumQueries >= 2)
    add_helper(sum1_p0, sum1_p1, helper_sum1_p0, helper_sum1_p1);
  if constexpr (kNumQueries >= 3)
    add_helper(sum2_p0, sum2_p1, helper_sum2_p0, helper_sum2_p1);
  if constexpr (kNumQueries >= 4)
    add_helper(sum3_p0, sum3_p1, helper_sum3_p0, helper_sum3_p1);
  if constexpr (kNumQueries >= 5)
    add_helper(sum4_p0, sum4_p1, helper_sum4_p0, helper_sum4_p1);
  if constexpr (kNumQueries >= 6)
    add_helper(sum5_p0, sum5_p1, helper_sum5_p0, helper_sum5_p1);
  if constexpr (kNumQueries >= 7)
    add_helper(sum6_p0, sum6_p1, helper_sum6_p0, helper_sum6_p1);
  if constexpr (kNumQueries >= 8)
    add_helper(sum7_p0, sum7_p1, helper_sum7_p0, helper_sum7_p1);
#endif
}

// Performs tiled flash attention for arbitrary number of queries
// It depends on kv being tiled.
// Runs 2 loops one over tiles, and inner one over queries(up to 4 at a time).
// It moves NF*2 timesteps forward in kv at a time.
// Args:
// kvs - hwy::Span of MatPtrT<KV_T> of shape (kvs, (tile_count, qkv_dim *
// kTileSize * 2)) This span allows to pass kv cache that is not contiguous,
// all except for the last one should have theirs row count be true,
// as it will be used to figure out when to switch to the next one.
// q_T_in_groups_up_to_4 - Span of float* All except last float*
// should have (qkv_dim, 4) Last one can have any size up to 4.
// q_scales - Span of float of shape (q_count,) used for Queries in int16 format
// start_pos_per_query - first position in kv to attend to (inclusive)
// last_pos_per_query - last position in kv to attend to (inclusive)
// queries_per_timestep - how many queries begin/end on the same timestep
// attention_shape - see struct definition for more details.
// att_cap - soft cap on attention logits
// att_out - MatPtrT<float> of shape (q_count, qkv_dim), used directly as the
// online-softmax accumulator via aligned loads/stores, so each row must be
// aligned to the SIMD vector size. It is in-out: initialize it to zero before
// the first call. Rows of queries that attend to no position are left
// unchanged, so it can be carried across calls over successive kv chunks
// together with exp_denominator_sums and max_logits.
// exp_denominator_sums and max_logits - float* of shape (q_count,), holding
// the running online-softmax denominator and maximum logit per query. Only
// entries [0, q_count) are read and written. They are in-out: initialize them
// to 0.0f and -std::numeric_limits<float>::max() / 2 respectively before the
// first call. If you need to compute over multiple chunks of kvs, you can
// keep the values between calls to this function and avoid an explicit merge.
template <int kNumQueriesPerLoop, typename KV_T, typename Q_T, class DF,
          class DU>
static HWY_INLINE void ComputeQKMacroTile(
    DF df, DU du, const KV_T* const* HWY_RESTRICT kv_tiles,
    const Q_T* HWY_RESTRICT q_base, size_t qkv_dim, size_t q_count,
    size_t position, size_t actual_block_size, size_t step_size,
    const size_t* HWY_RESTRICT min_start_pos_per_group,
    const size_t* HWY_RESTRICT max_last_pos_per_group,
    float* HWY_RESTRICT softmax_buf_ptr, size_t kBlockSize,
    size_t macro_block_start_pos) {
  using VF = hn::Vec<DF>;
  constexpr int kTileSize = gcpp::KVCache::kTileSize;
  size_t actual_steps = actual_block_size / step_size;

  for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
    size_t step_pos = position + step_idx * step_size;

    const size_t pos_in_tile = step_pos % kTileSize;
    const KV_T* tile_base =
        kv_tiles[step_pos / kTileSize - position / kTileSize];

    auto process_q_bundle = [&]<int kNumQueries>(size_t query_idx) HWY_ATTR {
      size_t loop_idx = query_idx / kNumQueriesPerLoop;
      if (step_pos + step_size <= min_start_pos_per_group[loop_idx] ||
          step_pos > max_last_pos_per_group[loop_idx]) {
        return;
      }

      VF x_0_p_0, x_0_p_1, x_1_p_0, x_1_p_1, x_2_p_0, x_2_p_1, x_3_p_0, x_3_p_1;
      VF x_4_p_0, x_4_p_1, x_5_p_0, x_5_p_1, x_6_p_0, x_6_p_1, x_7_p_0, x_7_p_1;
      const Q_T* HWY_RESTRICT q_group = q_base + query_idx * qkv_dim;

      if constexpr (IsF32<Q_T>()) {
        const KV_T* k_transposed_tile = tile_base + pos_in_tile;
        QDotKTilexUpTo8TransposedKDoubleWidth<kNumQueries>(
            df, q_group, k_transposed_tile, qkv_dim, x_0_p_0, x_0_p_1, x_1_p_0,
            x_1_p_1, x_2_p_0, x_2_p_1, x_3_p_0, x_3_p_1, x_4_p_0, x_4_p_1,
            x_5_p_0, x_5_p_1, x_6_p_0, x_6_p_1, x_7_p_0, x_7_p_1);
      } else if constexpr (IsBF16<Q_T>()) {
        const KV_T* k_transposed_tile = tile_base + pos_in_tile * 2;
        QDotKTilexUpTo8TransposedKDoubleWidthBF16<kNumQueries>(
            df, q_group, k_transposed_tile, qkv_dim, x_0_p_0, x_0_p_1, x_1_p_0,
            x_1_p_1, x_2_p_0, x_2_p_1, x_3_p_0, x_3_p_1, x_4_p_0, x_4_p_1,
            x_5_p_0, x_5_p_1, x_6_p_0, x_6_p_1, x_7_p_0, x_7_p_1);
      } else if constexpr (IsInt16<Q_T>()) {
        const KV_T* k_transposed_tile = tile_base + pos_in_tile * 2;
        QDotKTilexUpTo8TransposedKDoubleWidthInt16<kNumQueries>(
            df, q_group, k_transposed_tile, qkv_dim, x_0_p_0, x_0_p_1, x_1_p_0,
            x_1_p_1, x_2_p_0, x_2_p_1, x_3_p_0, x_3_p_1, x_4_p_0, x_4_p_1,
            x_5_p_0, x_5_p_1, x_6_p_0, x_6_p_1, x_7_p_0, x_7_p_1);
      } else if constexpr (IsInt8<Q_T>()) {
        const int8_t* k_transposed_tile =
            HWY_RCAST_ALIGNED(const int8_t*, tile_base);
        const int32_t* k_sums = HWY_RCAST_ALIGNED(const int32_t*,
            k_transposed_tile + qkv_dim * 2 * kTileSize +
            kTileSize * 2 * sizeof(BF16));
        const int8_t* k_ptr = k_transposed_tile + pos_in_tile * 4;
        const int32_t* k_sums_ptr = k_sums + pos_in_tile;

        QDotKTilexVNNI<kNumQueries>(
            df, reinterpret_cast<const int8_t*>(q_group), k_ptr, qkv_dim,
            k_sums_ptr, x_0_p_0, x_0_p_1, x_1_p_0, x_1_p_1, x_2_p_0, x_2_p_1,
            x_3_p_0, x_3_p_1, x_4_p_0, x_4_p_1, x_5_p_0, x_5_p_1, x_6_p_0,
            x_6_p_1, x_7_p_0, x_7_p_1);
      }

      float* softmax_buf_step_ptr = softmax_buf_ptr + query_idx * kBlockSize +
                                    (step_pos - macro_block_start_pos);
      auto store_logits = [&](const VF& x_p0, const VF& x_p1,
                              size_t q) HWY_ATTR {
        hn::StoreU(x_p0, df, softmax_buf_step_ptr + q * kBlockSize + 0);
        hn::StoreU(x_p1, df,
                   softmax_buf_step_ptr + q * kBlockSize + hn::Lanes(df));
      };

      if constexpr (kNumQueries >= 1) store_logits(x_0_p_0, x_0_p_1, 0);
      if constexpr (kNumQueries >= 2) store_logits(x_1_p_0, x_1_p_1, 1);
      if constexpr (kNumQueries >= 3) store_logits(x_2_p_0, x_2_p_1, 2);
      if constexpr (kNumQueries >= 4) store_logits(x_3_p_0, x_3_p_1, 3);
      if constexpr (kNumQueries >= 5) store_logits(x_4_p_0, x_4_p_1, 4);
      if constexpr (kNumQueries >= 6) store_logits(x_5_p_0, x_5_p_1, 5);
      if constexpr (kNumQueries >= 7) store_logits(x_6_p_0, x_6_p_1, 6);
      if constexpr (kNumQueries >= 8) store_logits(x_7_p_0, x_7_p_1, 7);
    };

    size_t q_idx = 0;
    while (q_idx + kNumQueriesPerLoop <= q_count) {
      process_q_bundle.template operator()<kNumQueriesPerLoop>(q_idx);
      q_idx += kNumQueriesPerLoop;
    }
    if (q_idx < q_count) {
      size_t rem_q = q_count - q_idx;
      if (rem_q >= 8) {
        process_q_bundle.template operator()<8>(q_idx);
        q_idx += 8;
        rem_q -= 8;
      }
      if (rem_q >= 4) {
        process_q_bundle.template operator()<4>(q_idx);
        q_idx += 4;
        rem_q -= 4;
      }
      if (rem_q >= 2) {
        process_q_bundle.template operator()<2>(q_idx);
        q_idx += 2;
        rem_q -= 2;
      }
      if (rem_q >= 1) {
        process_q_bundle.template operator()<1>(q_idx);
      }
    }
  }
}

template <int kNumQueries, typename Q_T, typename KV_T, class DF, class DU,
          class VF = hn::Vec<DF>>
static HWY_INLINE void UpdateOnlineSoftmaxAndPackSingleQuery(
    DF df, DU du, float* HWY_RESTRICT q_logits, size_t actual_block_size,
    size_t q,  // global query index
    float* HWY_RESTRICT max_logits, float* HWY_RESTRICT exp_denominator_sums,
    size_t q_offset,  // local query index in the group
    float* HWY_RESTRICT scales_old, float* HWY_RESTRICT q_scales_new,
    size_t step_size, void* HWY_RESTRICT step_consts_buf,
    float* HWY_RESTRICT step_q_scales_s_buf_ptr, size_t actual_steps,
    const BF16* const* HWY_RESTRICT step_microscaling_v_ptrs,
    const BF16* const* HWY_RESTRICT step_microscaling_k_ptrs, float q_scale_val,
    float att_cap, float one_over_cap, size_t position, size_t first_pos,
    size_t last_pos) {
  constexpr size_t kMaxLanes = hn::MaxLanes(df);
  const size_t L_f = hn::Lanes(df);
  const size_t unroll_step = 4 * L_f;
  using DI16 = hn::Repartition<int16_t, DF>;
  const DI16 di16;
  using DBF = hn::Repartition<BF16, DF>;
  const DBF dbf;
  using DU8 = hn::Repartition<uint8_t, DI16>;
  [[maybe_unused]] const DU8 du8;
  const auto du8_half = hn::Half<DU8>();
  using D1 = hn::CappedTag<float, 1>;
  const D1 d1;

  VF v_max = hn::Set(df, kMaskedLogitVal);

  for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
    size_t step_pos = position + step_idx * step_size;
    float* ptr = q_logits + step_idx * step_size;
    VF p0 = hn::LoadU(df, ptr);
    VF p1 = hn::LoadU(df, ptr + L_f);

    if constexpr (IsInt8<KV_T>()) {
      const PackedSpan<const BF16> scales_span =
          MakeConstSpan(step_microscaling_k_ptrs[step_idx], 2 * L_f);
      VF scales_p0, scales_p1;
      Decompress2(df, scales_span, 0, scales_p0, scales_p1);
      p0 = hn::Mul(p0, scales_p0);
      p1 = hn::Mul(p1, scales_p1);
    }
    if constexpr (IsInt16<Q_T>() || IsInt8<Q_T>()) {
      VF s = hn::Set(df, q_scale_val);
      p0 = hn::Mul(p0, s);
      p1 = hn::Mul(p1, s);
    }
    if (att_cap > 0.0f) {
      VF cap = hn::Set(df, att_cap);
      VF one_over_cap_vec = hn::Set(df, one_over_cap);
      p0 = hn::Mul(cap, hn::FastTanh(df, hn::Mul(p0, one_over_cap_vec)));
      p1 = hn::Mul(cap, hn::FastTanh(df, hn::Mul(p1, one_over_cap_vec)));
    }
    if (step_pos < first_pos || step_pos + step_size - 1 > last_pos) {
      ApplyMasking<1>(df, du, step_pos, &first_pos, &last_pos, p0, p1, p0, p1,
                      p0, p1, p0, p1, p0, p1, p0, p1, p0, p1, p0, p1);
    }

    hn::StoreU(p0, df, ptr);
    hn::StoreU(p1, df, ptr + L_f);
    v_max = hn::Max(v_max, hn::Max(p0, p1));
  }
  float known_block_max = hn::ReduceMax(df, v_max);

  float old_m = max_logits[q];
  float old_sum = exp_denominator_sums[q];
  float new_m = std::max(old_m, known_block_max);

  float block_sum = 0.0f;
  VF v_sum0 = hn::Zero(df);
  VF v_sum1 = hn::Zero(df);
  VF v_sum2 = hn::Zero(df);
  VF v_sum3 = hn::Zero(df);
  VF v_new_m = hn::Set(df, new_m);

  size_t t = 0;
  for (; t + unroll_step <= actual_block_size; t += unroll_step) {
    VF v_logits0 = hn::LoadU(df, q_logits + t);
    VF v_logits1 = hn::LoadU(df, q_logits + t + L_f);
    VF v_logits2 = hn::LoadU(df, q_logits + t + 2 * L_f);
    VF v_logits3 = hn::LoadU(df, q_logits + t + 3 * L_f);

    VF v_exp0 = hn::FastExpMinusOrZero(df, hn::Sub(v_logits0, v_new_m));
    VF v_exp1 = hn::FastExpMinusOrZero(df, hn::Sub(v_logits1, v_new_m));
    VF v_exp2 = hn::FastExpMinusOrZero(df, hn::Sub(v_logits2, v_new_m));
    VF v_exp3 = hn::FastExpMinusOrZero(df, hn::Sub(v_logits3, v_new_m));

    hn::StoreU(v_exp0, df, q_logits + t);
    hn::StoreU(v_exp1, df, q_logits + t + L_f);
    hn::StoreU(v_exp2, df, q_logits + t + 2 * L_f);
    hn::StoreU(v_exp3, df, q_logits + t + 3 * L_f);

    v_sum0 = hn::Add(v_sum0, v_exp0);
    v_sum1 = hn::Add(v_sum1, v_exp1);
    v_sum2 = hn::Add(v_sum2, v_exp2);
    v_sum3 = hn::Add(v_sum3, v_exp3);
  }
  for (; t + L_f <= actual_block_size; t += L_f) {
    VF v_logits = hn::LoadU(df, q_logits + t);
    VF v_exp = hn::FastExpMinusOrZero(df, hn::Sub(v_logits, v_new_m));
    hn::StoreU(v_exp, df, q_logits + t);
    v_sum0 = hn::Add(v_sum0, v_exp);
  }
  v_sum0 = hn::Add(hn::Add(v_sum0, v_sum1), hn::Add(v_sum2, v_sum3));
  if (t < actual_block_size) {
    const size_t remaining = actual_block_size - t;
    auto mask = hn::FirstN(df, remaining);
    VF v_logits = hn::LoadN(df, q_logits + t, remaining);
    VF v_exp = hn::FastExpMinusOrZero(df, hn::Sub(v_logits, v_new_m));
    hn::StoreN(v_exp, df, q_logits + t, remaining);
    v_sum0 = hn::MaskedAddOr(v_sum0, mask, v_sum0, v_exp);
  }
  block_sum = hn::ReduceSum(df, v_sum0);

  float scale_old = 1.0f;
  float q_scale = 0.0f;
  float new_sum = old_sum;

  if (new_m > kMaskedLogitVal) {
    float exp_diff = 1.0f;
    if (old_m != new_m) {
      auto v_diff = hn::Set(d1, old_m - new_m);
      auto v_exp = hn::FastExpMinusOrZero(d1, v_diff);
      exp_diff = hn::GetLane(v_exp);
    }
    new_sum = old_sum * exp_diff + block_sum;

    if (new_sum > 0.0f) {
      scale_old = (old_sum * exp_diff) / new_sum;
      q_scale = 1.0f / new_sum;
    }
  } else {
    new_m = old_m;
  }

  scales_old[q_offset] = scale_old;
  q_scales_new[q_offset] = q_scale;
  max_logits[q] = new_m;
  exp_denominator_sums[q] = new_sum;

  float block_max_val = 1e-10f;
  if constexpr (IsInt16<Q_T>() || IsInt8<Q_T>()) {
    VF v_block_max = hn::Zero(df);  // p >= 0 and v_scale >= 0.
    for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
      const float* ptr = q_logits + step_idx * step_size;
      VF p0 = hn::LoadU(df, ptr);
      VF p1 = hn::LoadU(df, ptr + L_f);
      if constexpr (IsInt8<KV_T>()) {
        const PackedSpan<const BF16> scales_span =
            MakeConstSpan(step_microscaling_v_ptrs[step_idx], 2 * L_f);
        VF v_scales_p0, v_scales_p1;
        Decompress2(df, scales_span, 0, v_scales_p0, v_scales_p1);
        p0 = hn::Mul(p0, v_scales_p0);
        p1 = hn::Mul(p1, v_scales_p1);
      }
      v_block_max = hn::Max(v_block_max, hn::Max(p0, p1));
    }
    block_max_val = HWY_MAX(hn::ReduceMax(df, v_block_max), 1e-10f);
  }

  for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
    const float* ptr = q_logits + step_idx * step_size;
    VF p0 = hn::LoadU(df, ptr);
    VF p1 = hn::LoadU(df, ptr + L_f);

    if constexpr (IsF32<Q_T>() || IsBF16<Q_T>()) {
      VF s = hn::Set(df, q_scale);
      p0 = hn::Mul(p0, s);
      p1 = hn::Mul(p1, s);
    } else if constexpr (IsInt16<Q_T>() || IsInt8<Q_T>()) {
      constexpr float kMaxQuantVal = IsInt16<Q_T>() ? 32767.0f : 255.0f;
      if (block_max_val > 1e-10f && q_scale > 0.0f) {
        float scale_to_quant = kMaxQuantVal / block_max_val;
        VF s_quant = hn::Set(df, scale_to_quant);
        p0 = hn::Mul(p0, s_quant);
        p1 = hn::Mul(p1, s_quant);
        for (size_t s_idx = 0; s_idx < actual_steps; ++s_idx) {
          step_q_scales_s_buf_ptr[s_idx * kNumQueries + q_offset] =
              q_scale * block_max_val / kMaxQuantVal;
        }
      } else {
        p0 = hn::Zero(df);
        p1 = hn::Zero(df);
        for (size_t s_idx = 0; s_idx < actual_steps; ++s_idx) {
          step_q_scales_s_buf_ptr[s_idx * kNumQueries + q_offset] = 0.0f;
        }
      }
    }

    if constexpr (IsInt8<KV_T>()) {
      const PackedSpan<const BF16> scales_span =
          MakeConstSpan(step_microscaling_v_ptrs[step_idx], 2 * L_f);
      VF v_scales_p0, v_scales_p1;
      Decompress2(df, scales_span, 0, v_scales_p0, v_scales_p1);
      p0 = hn::Mul(p0, v_scales_p0);
      p1 = hn::Mul(p1, v_scales_p1);
    }

    if constexpr (IsF32<Q_T>()) {
      float* dst = ((float*)step_consts_buf) +
                   step_idx * (kNumQueries * 2 * kMaxLanes) +
                   q_offset * 2 * kMaxLanes;
      hn::Store(p0, df, dst);
      hn::Store(p1, df, dst + kMaxLanes);
    } else if constexpr (IsInt16<Q_T>()) {
      int16_t* dst = ((int16_t*)step_consts_buf) +
                     step_idx * (kNumQueries * 2 * kMaxLanes) +
                     q_offset * 2 * kMaxLanes;
      auto i0 =
          hn::OrderedDemote2To(di16, hn::NearestInt(p0), hn::NearestInt(p1));
      hn::Store(i0, di16, dst);
    } else if constexpr (IsInt8<Q_T>()) {
      uint8_t* dst = ((uint8_t*)step_consts_buf) +
                     step_idx * (kNumQueries * 2 * kMaxLanes) +
                     q_offset * 2 * kMaxLanes;
      auto i0 =
          hn::OrderedDemote2To(di16, hn::NearestInt(p0), hn::NearestInt(p1));
      auto u0_half = hn::DemoteTo(du8_half, i0);
      hn::Store(u0_half, du8_half, dst);
    } else {
      BF16* dst = ((BF16*)step_consts_buf) +
                  step_idx * (kNumQueries * 2 * kMaxLanes) +
                  q_offset * 2 * kMaxLanes;
      auto bf0 = hn::OrderedDemote2To(dbf, p0, p1);
      hn::Store(bf0, dbf, dst);
    }
  }
}

template <typename Q_T>
using FlashStepBufT = hwy::If<
    IsF32<Q_T>(), float,
    hwy::If<IsInt16<Q_T>(), int16_t,
                       hwy::If<IsInt8<Q_T>(), uint8_t, BF16>>>;

template <int kNumQueries, int kNumQueriesPerLoop, typename KV_T, typename Q_T,
          class DF, class DU>
static HWY_INLINE void ComputeSoftmaxAndSVBundle(
    DF df, DU du, const KV_T* const* HWY_RESTRICT kv_tiles, size_t q_base_idx,
    size_t actual_q_count, size_t qkv_dim, const float* HWY_RESTRICT q_scales,
    size_t position, size_t actual_block_size, size_t step_size, float att_cap,
    float one_over_cap, const size_t* HWY_RESTRICT start_pos_per_query,
    const size_t* HWY_RESTRICT last_pos_per_query,
    const size_t* HWY_RESTRICT min_start_pos_per_group,
    const size_t* HWY_RESTRICT max_last_pos_per_group,
    const float* HWY_RESTRICT softmax_buf_ptr, float* HWY_RESTRICT max_logits,
    float* HWY_RESTRICT exp_denominator_sums, MatPtrT<float>& att_out,
    size_t kBlockSize, FlashStepBufT<Q_T>* HWY_RESTRICT step_consts_buf,
    const KV_T** HWY_RESTRICT step_v_tiles,
    const BF16** HWY_RESTRICT step_microscaling_v_ptrs,
    const BF16** HWY_RESTRICT step_microscaling_k_ptrs,
    const float** HWY_RESTRICT step_q_scales_s_ptrs,
    float* HWY_RESTRICT step_q_scales_s_buf) {
  constexpr int kTileSize = gcpp::KVCache::kTileSize;
  size_t actual_steps = actual_block_size / step_size;
  size_t loop_idx = q_base_idx / kNumQueriesPerLoop;
  if (position + actual_block_size <= min_start_pos_per_group[loop_idx] ||
      position > max_last_pos_per_group[loop_idx]) {
    return;
  }

  HWY_ALIGN float scales_old[kNumQueriesPerLoop];
  HWY_ALIGN float q_scales_new[kNumQueriesPerLoop];
  bool any_query_active = false;
  for (size_t i = 0; i < kNumQueriesPerLoop; ++i) {
    scales_old[i] = 1.0f;
    q_scales_new[i] = 0.0f;
  }

  for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
    size_t step_pos = position + step_idx * step_size;
    size_t pos_in_tile = step_pos % kTileSize;
    const KV_T* tile_base =
        kv_tiles[step_pos / kTileSize - position / kTileSize];
    step_v_tiles[step_idx] =
        tile_base + qkv_dim * kTileSize + pos_in_tile * qkv_dim;

    if constexpr (IsInt8<KV_T>()) {
      const BF16* microscaling_scales_k =
          reinterpret_cast<const BF16*>(tile_base + qkv_dim * 2 * kTileSize) +
          pos_in_tile;
      const BF16* microscaling_scales_v = microscaling_scales_k + kTileSize;
      step_microscaling_k_ptrs[step_idx] = microscaling_scales_k;
      step_microscaling_v_ptrs[step_idx] = microscaling_scales_v;
    }
    if constexpr (IsInt16<Q_T>() || IsInt8<Q_T>()) {
      step_q_scales_s_ptrs[step_idx] =
          step_q_scales_s_buf + step_idx * kNumQueries;
    }
  }

  for (size_t q_offset = 0; q_offset < actual_q_count; ++q_offset) {
    size_t q = q_base_idx + q_offset;
    if (position + actual_block_size <= start_pos_per_query[q] ||
        position > last_pos_per_query[q]) {
      // This query attends to no token in this block, but the multiply-add
      // below still runs over all kNumQueries rows with scales_old == 1.
      // Zero its step constants (and Int16/Int8 query scales) so that its
      // att_out row is left unchanged; otherwise stale step constants from a
      // previous group leak into att_out.
      constexpr size_t kMaxLanes = hn::MaxLanes(df);
      for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
        FlashStepBufT<Q_T>* dst = step_consts_buf +
                                  step_idx * (kNumQueries * 2 * kMaxLanes) +
                                  q_offset * 2 * kMaxLanes;
        hwy::ZeroBytes(dst, 2 * kMaxLanes * sizeof(FlashStepBufT<Q_T>));
        if constexpr (IsInt16<Q_T>() || IsInt8<Q_T>()) {
          step_q_scales_s_buf[step_idx * kNumQueries + q_offset] = 0.0f;
        }
      }
      continue;
    }
    any_query_active = true;
    float* q_logits = ((float*)softmax_buf_ptr) + q * kBlockSize;
    float q_scale_val = q_scales ? q_scales[q] : 1.0f;
    size_t first_pos = start_pos_per_query[q];
    size_t last_pos = last_pos_per_query[q];

    UpdateOnlineSoftmaxAndPackSingleQuery<kNumQueries, Q_T, KV_T>(
        df, du, q_logits, actual_block_size, q, max_logits,
        exp_denominator_sums, q_offset, scales_old, q_scales_new, step_size,
        step_consts_buf,
        (IsInt16<Q_T>() || IsInt8<Q_T>()) ? step_q_scales_s_buf : nullptr,
        actual_steps, step_microscaling_v_ptrs, step_microscaling_k_ptrs,
        q_scale_val, att_cap, one_over_cap, position, first_pos, last_pos);
  }
  if (!any_query_active) {
    return;
  }

  MatPtrT<float> group_out("group_out", Extents2D(kNumQueriesPerLoop, qkv_dim));
  // Accumulate directly into att_out (IN/OUT): rows are rescaled by
  // scales_old and the new P*V contribution is added in place.
  group_out.SetPtr(att_out.Row(q_base_idx), att_out.Stride());

  if constexpr (IsF32<Q_T>()) {
    MulByConstAndAddTileUpTo8<kNumQueries>(
        df, scales_old, actual_steps, step_consts_buf, step_v_tiles, group_out);
  } else if constexpr (IsInt16<Q_T>()) {
    MulByConstAndAddTileUpTo8_BF16_Int16<kNumQueries>(
        df, scales_old, actual_steps, step_consts_buf, step_v_tiles, group_out,
        step_q_scales_s_ptrs);
  } else if constexpr (IsInt8<Q_T>()) {
    MulByConstAndAddTileVNNI<kNumQueries>(df, scales_old, actual_steps,
                                          step_consts_buf, step_v_tiles,
                                          group_out, step_q_scales_s_ptrs);
  } else {
    MulByConstAndAddTileUpTo8_BF16<kNumQueries>(
        df, scales_old, actual_steps, step_consts_buf, step_v_tiles, group_out);
  }
}

// TileFlashAttention steps through KVCache::kTileSize (32) tokens at
// 2 * Lanes(FlashDF) tokens per step, so at most 16 float lanes (512 bits).
constexpr size_t kMaxFlashFloatLanes = gcpp::KVCache::kTileSize / 2;
static_assert(kMaxFlashFloatLanes == 16);
using FlashDF = hn::CappedTag<float, kMaxFlashFloatLanes>;

template <int kNumQueriesPerLoop, typename KV_T, typename Q_T>
struct TileFlashAttentionWorkspaceLayout {
  using StepBufT = FlashStepBufT<Q_T>;

  size_t padded_q_count;
  size_t softmax_offset, softmax_bytes;
  size_t pos_data_offset, pos_data_bytes;
  size_t step_consts_offset, step_consts_bytes;
  size_t step_v_tiles_offset, step_v_tiles_bytes;
  size_t step_mv_offset, step_mv_bytes;
  size_t step_mk_offset, step_mk_bytes;
  size_t step_qp_offset, step_qp_bytes;
  size_t step_qb_offset, step_qb_bytes;
  size_t total_bytes;

  constexpr TileFlashAttentionWorkspaceLayout(size_t q_count, size_t kBlockSize,
                                              size_t num_loops)
      : padded_q_count(hwy::RoundUpTo(
            q_count, HWY_MAX(size_t{16}, size_t(kNumQueriesPerLoop)))),
        softmax_offset(0),
        softmax_bytes(hwy::RoundUpTo(
            padded_q_count * kBlockSize * sizeof(float), HWY_ALIGNMENT)),
        pos_data_offset(softmax_offset + softmax_bytes),
        pos_data_bytes(
            hwy::RoundUpTo(2 * num_loops * sizeof(size_t), HWY_ALIGNMENT)),
        step_consts_offset(pos_data_offset + pos_data_bytes),
        step_consts_bytes(
            hwy::RoundUpTo(256 * kNumQueriesPerLoop * 2 * kMaxFlashFloatLanes *
                               sizeof(StepBufT),
                           HWY_ALIGNMENT)),
        step_v_tiles_offset(step_consts_offset + step_consts_bytes),
        step_v_tiles_bytes(
            hwy::RoundUpTo(256 * sizeof(const KV_T*), HWY_ALIGNMENT)),
        step_mv_offset(step_v_tiles_offset + step_v_tiles_bytes),
        step_mv_bytes(hwy::RoundUpTo(
            (IsInt8<KV_T>() ? 256 : 1) * sizeof(const BF16*), HWY_ALIGNMENT)),
        step_mk_offset(step_mv_offset + step_mv_bytes),
        step_mk_bytes(hwy::RoundUpTo(
            (IsInt8<KV_T>() ? 256 : 1) * sizeof(const BF16*), HWY_ALIGNMENT)),
        step_qp_offset(step_mk_offset + step_mk_bytes),
        step_qp_bytes(hwy::RoundUpTo((IsInt16<Q_T>() || IsInt8<Q_T>())
                                         ? 256 * sizeof(const float*)
                                         : sizeof(const float*),
                                     HWY_ALIGNMENT)),
        step_qb_offset(step_qp_offset + step_qp_bytes),
        step_qb_bytes(
            hwy::RoundUpTo((IsInt16<Q_T>() || IsInt8<Q_T>())
                               ? (256 * kNumQueriesPerLoop) * sizeof(float)
                               : sizeof(float),
                           HWY_ALIGNMENT)),
        total_bytes(step_qb_offset + step_qb_bytes) {}
};

template <int kNumQueriesPerLoop, typename KV_T, typename Q_T>
HWY_NOINLINE void TileFlashAttentionReturnExpSumsAndMaxLogitsImpl(
    const hwy::Span<const MatPtrT<KV_T>> kvs, size_t q_count,
    const Q_T* HWY_RESTRICT q_base, const hwy::Span<const float> q_scales,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, const float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  using DF = FlashDF;
  const DF df;
  static_assert(hn::MaxLanes(df) <= kMaxFlashFloatLanes);
  using DU = hn::Repartition<uint32_t, DF>;
  const DU du;

  constexpr int kTileSize = gcpp::KVCache::kTileSize;
  HWY_LANES_CONSTEXPR size_t kHTileSize = hn::Lanes(df);

  const size_t num_loops = hwy::DivCeil(q_count, kNumQueriesPerLoop);
  const size_t qkv_dim = att_out.Cols();
  HWY_DASSERT(kHTileSize <= hn::MaxLanes(df));
  constexpr size_t kBlockSizeBf16 = 256;
  constexpr size_t kBlockSizeInt8 =
      (HWY_REGISTERS >= 32) ? 256 : 64;
  constexpr size_t kBlockSize =
      IsInt8<KV_T>() ? kBlockSizeInt8 : kBlockSizeBf16;
  HWY_LANES_CONSTEXPR size_t step_size = 2 * kHTileSize;

  size_t smallest_start_pos = std::numeric_limits<size_t>::max();
  size_t largest_last_pos = std::numeric_limits<size_t>::min();
  for (size_t i = 0; i < start_pos_per_query.size(); ++i) {
    smallest_start_pos = std::min(smallest_start_pos, start_pos_per_query[i]);
    largest_last_pos = std::max(largest_last_pos, last_pos_per_query[i]);
  }

  TileFlashAttentionWorkspaceLayout<kNumQueriesPerLoop, KV_T, Q_T> layout(
      q_count, kBlockSize, num_loops);
  const size_t padded_q_count = layout.padded_q_count;

  // Use pre-allocated worker_workspace when available, resizing up if needed.
  hwy::AlignedFreeUniquePtr<uint8_t[]> workspace_fallback;
  uint8_t* raw_ptr = nullptr;
  if (worker_workspace != nullptr) {
    auto& ws = *worker_workspace;
    if (ws.size() < layout.total_bytes) {
      ws.resize(layout.total_bytes);
    }
    raw_ptr = ws.data();
  } else {
    workspace_fallback = hwy::AllocateAligned<uint8_t>(layout.total_bytes);
    raw_ptr = workspace_fallback.get();
  }

  float* softmax_buf_ptr =
      HWY_RCAST_ALIGNED(float*, raw_ptr + layout.softmax_offset);
  size_t* pos_data_ptr =
      HWY_RCAST_ALIGNED(size_t*, raw_ptr + layout.pos_data_offset);
  FlashStepBufT<Q_T>* step_consts_buf = HWY_RCAST_ALIGNED(
      FlashStepBufT<Q_T>*, raw_ptr + layout.step_consts_offset);
  const KV_T** step_v_tiles =
      HWY_RCAST_ALIGNED(const KV_T**, raw_ptr + layout.step_v_tiles_offset);
  const BF16** step_microscaling_v_ptrs =
      HWY_RCAST_ALIGNED(const BF16**, raw_ptr + layout.step_mv_offset);
  const BF16** step_microscaling_k_ptrs =
      HWY_RCAST_ALIGNED(const BF16**, raw_ptr + layout.step_mk_offset);
  const float** step_q_scales_s_ptrs =
      HWY_RCAST_ALIGNED(const float**, raw_ptr + layout.step_qp_offset);
  float* step_q_scales_s_buf =
      HWY_RCAST_ALIGNED(float*, raw_ptr + layout.step_qb_offset);

  hwy::Span<float> softmax_buf_span(softmax_buf_ptr,
                                    padded_q_count * kBlockSize);
  hwy::Span<size_t> min_start_pos_per_group(pos_data_ptr, num_loops);
  hwy::Span<size_t> max_last_pos_per_group(pos_data_ptr + num_loops, num_loops);

  for (size_t i = 0; i < num_loops; ++i) {
    size_t min_start = std::numeric_limits<size_t>::max();
    size_t max_last = 0;
    for (int j = 0; j < kNumQueriesPerLoop; ++j) {
      if (i * kNumQueriesPerLoop + j < q_count) {
        min_start = std::min(min_start,
                             start_pos_per_query[i * kNumQueriesPerLoop + j]);
        max_last =
            std::max(max_last, last_pos_per_query[i * kNumQueriesPerLoop + j]);
      }
    }
    min_start_pos_per_group[i] = min_start;
    max_last_pos_per_group[i] = max_last;
  }

  const size_t base_pos = smallest_start_pos - (smallest_start_pos % kTileSize);
  const size_t rem = smallest_start_pos % kTileSize;
  const size_t num_skipped_sub_tiles = rem / step_size;
  size_t position = base_pos + num_skipped_sub_tiles * step_size;
  [[maybe_unused]] float one_over_cap = 1.0f / att_cap;

  // Tile pointers of the current block, gathered forward-only. A block that
  // starts mid-tile spans one extra tile, which it shares with the next block.
  static_assert(kBlockSize % kTileSize == 0);
  constexpr size_t kBlockTiles = kBlockSize / kTileSize;
  const size_t first_tile = position / kTileSize;
  const bool unaligned_start = position % kTileSize != 0;
  const size_t tiles_per_block = kBlockTiles + unaligned_start;
  const KV_T* block_tiles[kBlockTiles + 1] = {};
  size_t kv_chunk = 0;
  size_t kv_row = first_tile;

  while (position <= largest_last_pos) {
    std::fill(softmax_buf_ptr, softmax_buf_ptr + padded_q_count * kBlockSize,
              kMaskedLogitVal);

    // A block that starts mid-tile shares its first tile with the last tile of
    // the previous block, so copy that pointer and gather only the new tiles.
    // Otherwise, the gather overwrites `block_tiles[0]`. Tiles past the end of
    // `kvs` clamp to its last tile.
    const bool reuse_first =
        unaligned_start && position / kTileSize != first_tile;
    block_tiles[0] = block_tiles[kBlockTiles];
    GatherKVTiles(kvs, kv_chunk, kv_row,
                  hwy::Span<const KV_T*>(block_tiles + reuse_first,
                                         tiles_per_block - reuse_first));

    // Call precisely with kBlockSize and allow bounded logic inside macros
    // instead of manually chunking
    ComputeQKMacroTile<kNumQueriesPerLoop>(
        df, du, block_tiles, q_base, qkv_dim, q_count, position, kBlockSize,
        step_size, min_start_pos_per_group.data(),
        max_last_pos_per_group.data(), softmax_buf_ptr, kBlockSize, position);

    auto dispatch_sv = [&]<int kQ>(size_t q_base_idx,
                                   size_t actual_q_count) HWY_ATTR {
      ComputeSoftmaxAndSVBundle<kQ, kNumQueriesPerLoop, KV_T, Q_T>(
          df, du, block_tiles, q_base_idx, actual_q_count, qkv_dim,
          q_scales.data(), position, kBlockSize, step_size, att_cap,
          one_over_cap, start_pos_per_query.data(), last_pos_per_query.data(),
          min_start_pos_per_group.data(), max_last_pos_per_group.data(),
          softmax_buf_ptr, max_logits, exp_denominator_sums, att_out,
          kBlockSize, step_consts_buf, step_v_tiles, step_microscaling_v_ptrs,
          step_microscaling_k_ptrs, step_q_scales_s_ptrs, step_q_scales_s_buf);
    };
    size_t q_base_idx = 0;

    // 1. Loop to process the full chunks
    while (q_base_idx + kNumQueriesPerLoop <= q_count) {
      dispatch_sv.template operator()<kNumQueriesPerLoop>(q_base_idx,
                                                          kNumQueriesPerLoop);
      q_base_idx += kNumQueriesPerLoop;
    }

    // 2. Ladder of ifs (Direct capacity checks)
    if constexpr (kNumQueriesPerLoop > 4) {
      if (q_base_idx + 4 <= q_count) {
        dispatch_sv.template operator()<4>(q_base_idx, 4);
        q_base_idx += 4;
      }
    }

    if constexpr (kNumQueriesPerLoop > 2) {
      if (q_base_idx + 2 <= q_count) {
        dispatch_sv.template operator()<2>(q_base_idx, 2);
        q_base_idx += 2;
      }
    }

    if constexpr (kNumQueriesPerLoop > 1) {
      if (q_base_idx + 1 <= q_count) {
        dispatch_sv.template operator()<1>(q_base_idx, 1);
        q_base_idx += 1;
      }
    }

    position += kBlockSize;
  }
}

template <typename KV_T, typename Q_T>
HWY_NOINLINE void TileFlashAttentionReturnExpSumsAndMaxLogits(
    const hwy::Span<const MatPtrT<KV_T>> kvs, size_t q_count,
    const Q_T* HWY_RESTRICT q_base, const hwy::Span<const float> q_scales,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, const float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  constexpr int kDefaultChunkSize = (HWY_REGISTERS >= 32) ? 8 : 4;
  TileFlashAttentionReturnExpSumsAndMaxLogitsImpl<kDefaultChunkSize, KV_T, Q_T>(
      kvs, q_count, q_base, q_scales, start_pos_per_query, last_pos_per_query,
      att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
}

void DispatchTileFlashAttentionReturnExpSumsAndMaxLogits(
    hwy::Span<const MatPtr> kvs, size_t q_count,
    const float* HWY_RESTRICT q_base,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, const float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  CallUpcastedKVs(kvs, [&](const auto& kv_t) {
    return TileFlashAttentionReturnExpSumsAndMaxLogits(
        kv_t, q_count, q_base, {}, start_pos_per_query, last_pos_per_query,
        att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
  });
}

void DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsBF16(
    hwy::Span<const MatPtr> kvs, size_t q_count,
    const BF16* HWY_RESTRICT q_base,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, const float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  CallUpcastedKVs(kvs, [&](const auto& kv_t) {
    return TileFlashAttentionReturnExpSumsAndMaxLogits<
        typename std::decay_t<decltype(kv_t[0])>::T, BF16>(
        kv_t, q_count, q_base, {}, start_pos_per_query, last_pos_per_query,
        att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
  });
}

void DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsAMX(
    hwy::Span<const MatPtr> kvs, size_t q_count,
    const BF16* HWY_RESTRICT q_base,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, const float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits) {
  TileFlashAttentionReturnExpSumsAndMaxLogitsAMX(
      kvs, q_count, q_base, start_pos_per_query, last_pos_per_query, att_cap,
      att_out, exp_denominator_sums, max_logits);
}

void DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsAMXInt8(
    hwy::Span<const MatPtr> kvs, size_t q_count,
    const int8_t* HWY_RESTRICT q_base, const hwy::Span<const float> q_scales,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, const float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  TileFlashAttentionReturnExpSumsAndMaxLogitsAMXInt8(
      kvs, q_count, q_base, q_scales, start_pos_per_query, last_pos_per_query,
      att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
}

bool AmxInt8Available() {
#if GEMMA_HAVE_AMX_INT8
  return hwy::HaveTile64BMatMulI8();
#else
  return false;
#endif
}

void DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsInt16(
    hwy::Span<const MatPtr> kvs, size_t q_count,
    const int16_t* HWY_RESTRICT q_base, const hwy::Span<const float> q_scales,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  for ([[maybe_unused]] auto&& mat : kvs) {
    HWY_DASSERT(mat.GetType() == Type::kInt8);
  }
  auto matptrs = MakeMatPtrVec<int8_t>(kvs);
  hwy::Span<const MatPtrT<int8_t>> matptrs_span(matptrs.data(), matptrs.size());

  return TileFlashAttentionReturnExpSumsAndMaxLogits(
      matptrs_span, q_count, q_base, q_scales, start_pos_per_query,
      last_pos_per_query, att_cap, att_out, exp_denominator_sums, max_logits,
      worker_workspace);
}

void DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsInt8(
    hwy::Span<const MatPtr> kvs, size_t q_count,
    const int8_t* HWY_RESTRICT q_base, const hwy::Span<const float> q_scales,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  for ([[maybe_unused]] auto&& mat : kvs) {
    HWY_DASSERT(mat.GetType() == Type::kInt8);
  }
  auto matptrs = MakeMatPtrVec<int8_t>(kvs);
  hwy::Span<const MatPtrT<int8_t>> matptrs_span(matptrs.data(), matptrs.size());

  return TileFlashAttentionReturnExpSumsAndMaxLogits(
      matptrs_span, q_count, q_base, q_scales, start_pos_per_query,
      last_pos_per_query, att_cap, att_out, exp_denominator_sums, max_logits,
      worker_workspace);
}

template <typename MatT>
MatT GetKVTypeHelper(const hwy::Span<const MatPtrT<MatT>>&);

void DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulation(
    hwy::Span<const MatPtr> kvs, size_t q_count,
    const BF16* HWY_RESTRICT q_base,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, const float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  CallUpcastedKVs(kvs, [&](const auto& kv_t) {
    using KV_T = decltype(GetKVTypeHelper(kv_t));
    if constexpr (IsBF16<KV_T>()) {
      TileFlashAttentionReturnExpSumsAndMaxLogitsBF16(
          kv_t, q_count, q_base, {}, start_pos_per_query, last_pos_per_query,
          att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
    }
  });
}

void DispatchTileFlashAttentionReturnExpSumsAndMaxLogitsMatrixAccumulationInt8(
    hwy::Span<const MatPtr> kvs, size_t q_count,
    const int8_t* HWY_RESTRICT q_base, hwy::Span<const float> q_scales,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, const float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  CallUpcastedKVs(kvs, [&](const auto& kv_t) {
    using KV_T = decltype(GetKVTypeHelper(kv_t));
    if constexpr (IsInt8<KV_T>()) {
      TileFlashAttentionReturnExpSumsAndMaxLogitsBF16(
          kv_t, q_count, q_base, q_scales, start_pos_per_query,
          last_pos_per_query, att_cap, att_out, exp_denominator_sums,
          max_logits, worker_workspace);
    }
  });
}

// Implements flash attention for a strip of tiles of size 1, 4 or 8 query
// vectors by 2NF positions in K.
// It iterates through tiles in K from `params.min_start_pos / 2NF * 2NF` up to
// `params.max_last_pos` (rounded up to the nearest multiple of 2NF).
// Masking allows each row within a tile to have a different start and end
// position.
//
// @param params Tile148Params containing the extent of the strip and
//   size of the tiles.
// @param q The query matrix [batch_size * q_heads, qkv_dim] in BF16 format.
// @param k Key matrix from KV cache. K is always pre-transposed to shape:
//   [seq_len / 2kNF, layers * kv_heads * qkv_dim/2 * 2kNF * 2],
//   where the /2, *2 represents that pairs of qkv_dim elements are kept
//   together to make best use of BF16 dot product instructions.
// @param v Value matrix [seq_len, qkv_dim] from KV cache.
// @param layer_idx The index of the current transformer layer.
// @param activations Attention configurations and buffers.
// @param att_out Output buffer for attention results.
// @param ctx Threading context.
// @param worker Worker thread index.
template <size_t kVTileSize, typename QType, typename KVType>
Tile4FlashState TileFlashAttention148(
    const Tile148Params& params, const MatPtrT<QType>& q,
    const MatPtrT<KVType>& k, const MatPtrT<KVType>& v, const size_t layer_idx,
    const AttentionActivationsPtrs& activations, MatPtrT<float>& att_out,
    size_t qkv_dim, ThreadingContext& ctx, const size_t worker,
    AttentionImpl attention_impl) {
  constexpr Zones kZone =
      kVTileSize == 8
          ? Zones::kFlashAttentionTileFlashAttention8
          : (kVTileSize == 4 ? Zones::kFlashAttentionTileFlashAttention4
                             : Zones::kFlashAttentionTileFlashAttention1);
  GCPP_ZONE(ctx, worker, kZone);
  using DF = hn::ScalableTag<float>;
  const DF df;
  using VF = hn::Vec<DF>;
  float att_cap = activations.config.att_cap;
  float one_over_cap = att_cap > 0.0f ? 1.0f / att_cap : 0.0f;
  const size_t kHTileSize = 2 * hn::Lanes(df);
  float scales[kVTileSize];
  for (size_t i = 0; i < kVTileSize; ++i) {
    hwy::ZeroBytes(att_out.Row(0) + params.out_offsets[i],
                   qkv_dim * sizeof(att_out.Row(0)[0]));
  }
  Tile4FlashState state;
  size_t position = params.min_start_pos / kHTileSize * kHTileSize;
  while (position <= params.max_last_pos) {
    // Each pair of vectors covers 2NF positions in K, with up to 8 pairs of
    // vectors covering 1, 4 or 8 queries.
    VF x00, x01;
    VF HWY_MAYBE_UNUSED x10, x11;
    VF HWY_MAYBE_UNUSED x20, x21;
    VF HWY_MAYBE_UNUSED x30, x31;
    VF HWY_MAYBE_UNUSED x40, x41;
    VF HWY_MAYBE_UNUSED x50, x51;
    VF HWY_MAYBE_UNUSED x60, x61;
    VF HWY_MAYBE_UNUSED x70, x71;
    constexpr size_t kMaxNF = hn::MaxLanes(df);
    size_t v_pos[2 * kMaxNF];
    for (size_t i = 0; i < kHTileSize; ++i) {
      v_pos[i] = activations.div_seq_len.Remainder(position + i);
    }
    if constexpr (IsF32<QType>()) {
      if constexpr (HWY_NATIVE_DOT_BF16) {
        QDotKTile148FloatNative<kVTileSize>(df, q.Row(0), params.out_offsets,
                                            qkv_dim / 2, k, position, x00, x01,
                                            x10, x11, x20, x21, x30, x31, x40,
                                            x41, x50, x51, x60, x61, x70, x71);
      } else {
        QDotKTile148FloatNotNative<kVTileSize>(
            df, q.Row(0), params.out_offsets, qkv_dim / 2, k, position, x00,
            x01, x10, x11, x20, x21, x30, x31, x40, x41, x50, x51, x60, x61,
            x70, x71);
      }
    } else {
      if constexpr (HWY_NATIVE_DOT_BF16) {
        QDotKTile148BF16Native<kVTileSize>(df, q.Row(0), params.q_offsets,
                                           qkv_dim / 2, k, position, x00, x01,
                                           x10, x11, x20, x21, x30, x31, x40,
                                           x41, x50, x51, x60, x61, x70, x71);
      } else {
        QDotKTile148BF16NotNative<kVTileSize>(
            df, q.Row(0), params.q_offsets, qkv_dim / 2, k, position, x00, x01,
            x10, x11, x20, x21, x30, x31, x40, x41, x50, x51, x60, x61, x70,
            x71);
      }
    }
    if (att_cap > 0.0f) {
      // Compute tanh(x / cap) * cap, being LogitsSoftCap on the tile.
      ApplySoftCap<kVTileSize>(df, att_cap, one_over_cap, x00, x10, x20, x30,
                               x40, x50, x60, x70);
      ApplySoftCap<kVTileSize>(df, att_cap, one_over_cap, x01, x11, x21, x31,
                               x41, x51, x61, x71);
    }
    scales[0] = DoubleFlashAttentionRowVector(
        df, params.start_pos[0], position, params.last_pos[0], x00, x01,
        state.row_states[0].max, state.row_states[0].d);
    if constexpr (kVTileSize >= 4) {
      scales[1] = DoubleFlashAttentionRowVector(
          df, params.start_pos[1], position, params.last_pos[1], x10, x11,
          state.row_states[1].max, state.row_states[1].d);
      scales[2] = DoubleFlashAttentionRowVector(
          df, params.start_pos[2], position, params.last_pos[2], x20, x21,
          state.row_states[2].max, state.row_states[2].d);
      scales[3] = DoubleFlashAttentionRowVector(
          df, params.start_pos[3], position, params.last_pos[3], x30, x31,
          state.row_states[3].max, state.row_states[3].d);
      MulByConstAndAddVT4Mem(df, scales, x00, x01, x10, x11, x20, x21, x30, x31,
                             v, v_pos, params.max_last_pos + 1 - position,
                             att_out.Row(0), params.out_offsets, qkv_dim);
    } else {
      MulByConstAndAddVT1Mem(df, scales, x00, x01, v, v_pos,
                             params.max_last_pos + 1 - position, att_out.Row(0),
                             params.out_offsets, qkv_dim);
    }
    if constexpr (kVTileSize >= 8) {
      scales[4] = DoubleFlashAttentionRowVector(
          df, params.start_pos[4], position, params.last_pos[4], x40, x41,
          state.row_states[4].max, state.row_states[4].d);
      scales[5] = DoubleFlashAttentionRowVector(
          df, params.start_pos[5], position, params.last_pos[5], x50, x51,
          state.row_states[5].max, state.row_states[5].d);
      scales[6] = DoubleFlashAttentionRowVector(
          df, params.start_pos[6], position, params.last_pos[6], x60, x61,
          state.row_states[6].max, state.row_states[6].d);
      scales[7] = DoubleFlashAttentionRowVector(
          df, params.start_pos[7], position, params.last_pos[7], x70, x71,
          state.row_states[7].max, state.row_states[7].d);
      MulByConstAndAddVT4Mem(df, scales + 4, x40, x41, x50, x51, x60, x61, x70,
                             x71, v, v_pos, params.max_last_pos + 1 - position,
                             att_out.Row(0), params.out_offsets + 4, qkv_dim);
    }
    position += kHTileSize;
  }
  return state;
}

HWY_INLINE void DispatchTileFlashAttention148(
    Tile148Params& params, const MatPtrT<BF16>& q, const MatPtrT<BF16>& k,
    const MatPtrT<BF16>& v, const size_t layer_idx,
    const AttentionActivationsPtrs& activations, MatPtrT<float>& att_out,
    size_t qkv_dim, ThreadingContext& ctx, const size_t worker,
    AttentionImpl attention_impl) {
  if (params.v_tile_size == k8xNFVTileSize) {
    params.end_state = TileFlashAttention148<k8xNFVTileSize>(
        params, q, k, v, layer_idx, activations, att_out, qkv_dim, ctx, worker,
        attention_impl);
  } else if (params.v_tile_size == k4xNFVTileSize) {
    params.end_state = TileFlashAttention148<k4xNFVTileSize>(
        params, q, k, v, layer_idx, activations, att_out, qkv_dim, ctx, worker,
        attention_impl);
  } else {
    params.end_state =
        TileFlashAttention148<1>(params, q, k, v, layer_idx, activations,
                                 att_out, qkv_dim, ctx, worker, attention_impl);
  }
}

// The vertical tile size is determined by the ability to use tiling and the
// target_parallelism. In practice the possible tile sizes in order of
// preference for efficiency are 8, 4, 1. The final tile size is chosen to be
// the largest possible that allows for target_parallelism parallel tasks.
size_t GetVTileSize(size_t kNF, size_t num_head_groups, size_t num_tokens,
                    size_t total_tasks, size_t target_parallelism) {
  const size_t kMaxEqualK = num_head_groups * num_tokens;
  if (total_tasks / k8xNFVTileSize >= target_parallelism &&
      kMaxEqualK >= k8xNFVTileSize && kNF >= k8xNFVTileSize) {
    return k8xNFVTileSize;
  }
  if (total_tasks / k4xNFVTileSize >= target_parallelism &&
      kMaxEqualK >= k4xNFVTileSize && kNF >= k4xNFVTileSize) {
    return k4xNFVTileSize;
  }
  return 1;
}

// Clears and fills the params vector with Tile148Params for the given
// num_tokens, target_parallelism, and layer_idx. Computes tile sizes and
// offsets for each tile to achieve target_parallelism.
void ComputeFlashParams(size_t num_tokens, const size_t target_parallelism,
                        size_t layer_idx, AttentionActivationsPtrs& activations,
                        QBatch& qbatch, AttentionImpl attention_impl,
                        std::vector<Tile148Params>& params) {
  const LayerConfig& layer_config = activations.config.layer_configs[layer_idx];
  const hwy::Divisor div_qbatch(qbatch.Size());
  const size_t qkv_dim = layer_config.qkv_dim;
  using DF = hn::ScalableTag<float>;
  const DF df;
  const size_t kNF = hn::Lanes(df);

  // A "head group" in the context of GQA refers to a collection of query
  // heads that share the same key and value heads.
  const size_t kHeadGroups = layer_config.heads / layer_config.kv_heads;
  const size_t token_batch = num_tokens * div_qbatch.GetDivisor();
  const size_t total_tasks = token_batch * layer_config.heads;
  size_t kVTileSize = GetVTileSize(kNF, kHeadGroups, num_tokens, total_tasks,
                                   target_parallelism);
  HWY_DASSERT(layer_config.heads != 0);
  // To maximize adjacent tasks with the same kv matrices, task index is encoded
  // thus: [qi][kv_head][batch_idx][head_group]. Note that the head index is
  // split into kv_head and head_group, since the head_group does not affect
  // the KV matrices, and kv_head does. batch_idx does not affect the KV
  // matrices, but does affect the last position in the sequence. qi affects
  // everything.
  params.clear();
  for (uint32_t qi = 0; qi < div_qbatch.GetDivisor(); ++qi) {
    for (uint32_t kv_head = 0; kv_head < layer_config.kv_heads; ++kv_head) {
      params.push_back(Tile148Params{
          .qi_index = qi,
          .kv_head = kv_head,
      });
      for (uint32_t batch_idx = 0; batch_idx < num_tokens; ++batch_idx) {
        const size_t pos = qbatch.Pos(qi) + batch_idx;
        const size_t start_pos = StartPos(pos, activations.config, layer_idx);
        size_t last = pos;
        const size_t prefix_end = qbatch.PrefixEnd(qi);
        if (prefix_end > 0 && prefix_end - 1 > last) {
          // last_pos is inclusive.
          const size_t window_size =
              activations.config.attention_window_sizes[layer_idx];
          last = HWY_MIN(prefix_end - 1, pos + window_size - 1);
        }
        for (size_t head_group = 0; head_group < kHeadGroups; ++head_group) {
          size_t tasks_remaining = kHeadGroups - head_group +
                                   kHeadGroups * (num_tokens - 1 - batch_idx);
          // We want to fill a tile of size kVTileSize or k4xNFVTileSize if
          // smaller, otherwise everything is singles to the next head group.
          size_t tasks_required = params.back().v_tile_size < k4xNFVTileSize
                                      ? k4xNFVTileSize
                                      : kVTileSize;
          if ((params.back().v_tile_size + tasks_remaining < tasks_required &&
               params.back().v_tile_size > 0) ||
              params.back().v_tile_size == kVTileSize) {
            // We don't have enough tasks remaining to fill a tile, or the
            // current tile is full so start new tile.
            params.push_back(Tile148Params{
                .qi_index = qi,
                .kv_head = kv_head,
            });
          }
          const size_t head = head_group + kHeadGroups * kv_head;
          const size_t tq_idx = div_qbatch.GetDivisor() * batch_idx + qi;
          auto& param = params.back();
          size_t offset = param.v_tile_size;
          param.q_offsets[offset] = activations.q_bf.Row(tq_idx) +
                                    head * qkv_dim - activations.q_bf.Row(0);
          param.out_offsets[offset] = activations.att_out.Row(tq_idx) +
                                      head * qkv_dim -
                                      activations.att_out.Row(0);
          param.tq_idx[offset] = tq_idx;
          param.start_pos[offset] = start_pos;
          param.min_start_pos = HWY_MIN(param.min_start_pos, start_pos);
          param.last_pos[offset] = last;
          param.max_last_pos = HWY_MAX(param.max_last_pos, last);
          ++param.v_tile_size;
        }
      }
    }
  }
}

// Returns the maximum number of tiles needed for any query in the batch.
size_t GetMaxTiles(const std::vector<Tile148Params>& params,
                   const size_t kHTileSize) {
  size_t max_tiles = 0;
  for (const auto& param : params) {
    size_t start = param.min_start_pos / kHTileSize;
    size_t last = param.max_last_pos / kHTileSize;
    max_tiles = HWY_MAX(last + 1 - start, max_tiles);
  }
  return max_tiles;
}

// Splits params into smaller k-strips to allow for more parallelism.
// The strips are of size num_tiles_per_task * kHTileSize.
// split_params is cleared and filled with the split tasks.
void SplitTasksByKPos(std::vector<Tile148Params>& params,
                      const size_t kHTileSize, const size_t num_tiles_per_task,
                      const size_t out_stride, const size_t max_splits,
                      std::vector<Tile148Params>& split_params) {
  split_params.clear();
  for (auto& param : params) {
    param.split_index = split_params.size();
    size_t start = param.min_start_pos / kHTileSize;
    size_t last = param.max_last_pos / kHTileSize;
    for (size_t tile_pos = start; tile_pos <= last;
         tile_pos += num_tiles_per_task) {
      auto& split_param = split_params.emplace_back(param);
      split_param.i_of_n = (tile_pos - start) / num_tiles_per_task;
      split_param.n_of_n = hwy::DivCeil(last - start, num_tiles_per_task);
      uint32_t tile_last = (tile_pos + num_tiles_per_task) * kHTileSize - 1;
      if (tile_last < param.max_last_pos) {
        split_param.max_last_pos = tile_last;
        for (auto& last_pos : split_param.last_pos) {
          last_pos = std::min(last_pos, tile_last);
        }
      }
      uint32_t tile_start = tile_pos * kHTileSize;
      if (tile_start > param.min_start_pos) {
        split_param.min_start_pos = tile_start;
        for (auto& start_pos : split_param.start_pos) {
          start_pos = std::max(start_pos, tile_start);
        }
      }
      if (split_param.i_of_n > 0) {
        HWY_DASSERT(split_param.n_of_n <= max_splits &&
                    split_param.i_of_n < max_splits);
        for (size_t i = 0; i < split_param.v_tile_size; ++i) {
          split_param.tq_idx[i] =
              param.tq_idx[i] * max_splits + split_param.i_of_n - 1;
          split_param.out_offsets[i] =
              param.out_offsets[i] +
              (split_param.tq_idx[i] - param.tq_idx[i]) * out_stride;
        }
      }
    }
  }
}

// Clears and fills activations.flash_params with Tile148Params for the
// given num_tokens, target_parallelism, and layer_idx. Computes tile sizes and
// offsets for each tile to achieve target_parallelism.
// If the parallelism is insufficient for this processor type, and the sequence
// length is sufficient, the tiles are upgraded to k4xNFVTileSize and the tasks
// are split along the k positions to achieve the desired parallelism.
// If splitting was required, returns that factor by which the tiles were
// upgraded, k4xNFVTileSize, otherwise returns 0.
uint32_t ComputeAndSplitFlashParams(const size_t kNF, const size_t num_tokens,
                                    const size_t target_parallelism,
                                    size_t layer_idx,
                                    AttentionActivationsPtrs& activations,
                                    QBatch& qbatch, ThreadingContext& ctx,
                                    AttentionImpl attention_impl) {
  ComputeFlashParams(num_tokens, target_parallelism, layer_idx, activations,
                     qbatch, attention_impl, activations.flash_params);
  size_t target_workers = std::min(ctx.pools.MaxWorkers(), target_parallelism);
  const size_t token_batch = num_tokens * qbatch.Size();
  const size_t max_splits =
      token_batch != 0 ? activations.att_out_reps.Rows() / token_batch : 0;
  if (max_splits >= 2 && activations.flash_params.size() < target_workers) {
    // Insufficient parallelism for this processor type. Try splitting along the
    // k positions.
    size_t max_tiles = GetMaxTiles(activations.flash_params, 2 * kNF);
    size_t desired_tiles_per_task = hwy::DivCeil(
        activations.flash_params.size() * max_tiles, target_workers);
    // The cost of combining split tasks is significant, so we want a minimum
    // number of tiles per task, and we want to use k4xNFVTileSize if possible.
    constexpr size_t kMinTilesPerTask = 4;
    if (desired_tiles_per_task >= k4xNFVTileSize * kMinTilesPerTask) {
      // We can afford to use k4xNFVTileSize vertically, so recompute params.
      ComputeFlashParams(num_tokens,
                         activations.flash_params.size() / k4xNFVTileSize,
                         layer_idx, activations, qbatch, attention_impl,
                         activations.flash_params);
      max_tiles = GetMaxTiles(activations.flash_params, 2 * kNF);
      desired_tiles_per_task =
          hwy::DivCeil(desired_tiles_per_task, k4xNFVTileSize);
      desired_tiles_per_task = HWY_MAX(desired_tiles_per_task,
                                       hwy::DivCeil(max_tiles, max_splits));
      SplitTasksByKPos(
          activations.flash_params, 2 * kNF, desired_tiles_per_task,
          activations.att_out_reps.Stride(), max_splits,
          activations.split_flash_params);
      return k4xNFVTileSize;
    }
  }
  return 0;
}

// Combines results from split tasks, processing kNumNF * NF qkv values where
// kNumNF can be 1 4 or 16. This enables the intermediate results to be held in
// registers, which speeds up the combination step significantly.
template <size_t kNumNF>
void CombineSplitTasks1416(hwy::Span<const Tile148Params> params,
                           size_t tile_pos, size_t qkv_offset,
                           AttentionActivationsPtrs& activations) {
  using DF = hn::ScalableTag<float>;
  const DF df;
  using VF = hn::Vec<DF>;
  const size_t kNF = hn::Lanes(df);
  float overall_m = params[0].end_state.row_states[tile_pos].max;
  float overall_d = params[0].end_state.row_states[tile_pos].d;
  float* HWY_RESTRICT att_out =
      activations.att_out.Row(0) + params[0].out_offsets[tile_pos] + qkv_offset;
  VF result_0 = hn::Load(df, att_out);
  VF result_1, result_2, result_3, result_4, result_5, result_6, result_7;
  VF result_8, result_9, result_10, result_11, result_12, result_13, result_14;
  VF result_15;
  if constexpr (kNumNF > 1) {
    result_1 = hn::Load(df, att_out + kNF);
    result_2 = hn::Load(df, att_out + 2 * kNF);
    result_3 = hn::Load(df, att_out + 3 * kNF);
  }
  if constexpr (kNumNF == 16) {
    result_4 = hn::Load(df, att_out + 4 * kNF);
    result_5 = hn::Load(df, att_out + 5 * kNF);
    result_6 = hn::Load(df, att_out + 6 * kNF);
    result_7 = hn::Load(df, att_out + 7 * kNF);
    result_8 = hn::Load(df, att_out + 8 * kNF);
    result_9 = hn::Load(df, att_out + 9 * kNF);
    result_10 = hn::Load(df, att_out + 10 * kNF);
    result_11 = hn::Load(df, att_out + 11 * kNF);
    result_12 = hn::Load(df, att_out + 12 * kNF);
    result_13 = hn::Load(df, att_out + 13 * kNF);
    result_14 = hn::Load(df, att_out + 14 * kNF);
    result_15 = hn::Load(df, att_out + 15 * kNF);
  }
  for (size_t i = 1; i < params.size() && params[i].i_of_n > 0; ++i) {
    float m = params[i].end_state.row_states[tile_pos].max;
    float d = params[i].end_state.row_states[tile_pos].d;
    float new_m = std::max(overall_m, m);
    // Scale factor for existing total given the change in max.
    float old_scale = overall_d * std::exp(overall_m - new_m);
    // Scale factor for new group to add.
    float new_scale = d * std::exp(m - new_m);
    float new_d = old_scale + new_scale;
    float one_over_d = 1.0f / new_d;
    old_scale *= one_over_d;
    new_scale *= one_over_d;
    overall_m = new_m;
    overall_d = new_d;
    float* HWY_RESTRICT att_in = activations.att_out_reps.Row(0) +
                                 params[i].out_offsets[tile_pos] + qkv_offset;
    VF old_scale_vec = hn::Set(df, old_scale);
    VF new_scale_vec = hn::Set(df, new_scale);
    result_0 = hn::Mul(result_0, old_scale_vec);
    result_0 = hn::MulAdd(hn::Load(df, att_in), new_scale_vec, result_0);
    if constexpr (kNumNF > 1) {
      result_1 = hn::Mul(result_1, old_scale_vec);
      result_2 = hn::Mul(result_2, old_scale_vec);
      result_3 = hn::Mul(result_3, old_scale_vec);
      result_1 =
          hn::MulAdd(hn::Load(df, att_in + kNF), new_scale_vec, result_1);
      result_2 =
          hn::MulAdd(hn::Load(df, att_in + 2 * kNF), new_scale_vec, result_2);
      result_3 =
          hn::MulAdd(hn::Load(df, att_in + 3 * kNF), new_scale_vec, result_3);
    }
    if constexpr (kNumNF == 16) {
      result_4 = hn::Mul(result_4, old_scale_vec);
      result_5 = hn::Mul(result_5, old_scale_vec);
      result_6 = hn::Mul(result_6, old_scale_vec);
      result_7 = hn::Mul(result_7, old_scale_vec);
      result_8 = hn::Mul(result_8, old_scale_vec);
      result_9 = hn::Mul(result_9, old_scale_vec);
      result_10 = hn::Mul(result_10, old_scale_vec);
      result_11 = hn::Mul(result_11, old_scale_vec);
      result_12 = hn::Mul(result_12, old_scale_vec);
      result_13 = hn::Mul(result_13, old_scale_vec);
      result_14 = hn::Mul(result_14, old_scale_vec);
      result_15 = hn::Mul(result_15, old_scale_vec);
      result_4 =
          hn::MulAdd(hn::Load(df, att_in + 4 * kNF), new_scale_vec, result_4);
      result_5 =
          hn::MulAdd(hn::Load(df, att_in + 5 * kNF), new_scale_vec, result_5);
      result_6 =
          hn::MulAdd(hn::Load(df, att_in + 6 * kNF), new_scale_vec, result_6);
      result_7 =
          hn::MulAdd(hn::Load(df, att_in + 7 * kNF), new_scale_vec, result_7);
      result_8 =
          hn::MulAdd(hn::Load(df, att_in + 8 * kNF), new_scale_vec, result_8);
      result_9 =
          hn::MulAdd(hn::Load(df, att_in + 9 * kNF), new_scale_vec, result_9);
      result_10 =
          hn::MulAdd(hn::Load(df, att_in + 10 * kNF), new_scale_vec, result_10);
      result_11 =
          hn::MulAdd(hn::Load(df, att_in + 11 * kNF), new_scale_vec, result_11);
      result_12 =
          hn::MulAdd(hn::Load(df, att_in + 12 * kNF), new_scale_vec, result_12);
      result_13 =
          hn::MulAdd(hn::Load(df, att_in + 13 * kNF), new_scale_vec, result_13);
      result_14 =
          hn::MulAdd(hn::Load(df, att_in + 14 * kNF), new_scale_vec, result_14);
      result_15 =
          hn::MulAdd(hn::Load(df, att_in + 15 * kNF), new_scale_vec, result_15);
    }
  }
  hn::Store(result_0, df, att_out);
  if constexpr (kNumNF > 1) {
    hn::Store(result_1, df, att_out + kNF);
    hn::Store(result_2, df, att_out + 2 * kNF);
    hn::Store(result_3, df, att_out + 3 * kNF);
  }
  if constexpr (kNumNF == 16) {
    hn::Store(result_4, df, att_out + 4 * kNF);
    hn::Store(result_5, df, att_out + 5 * kNF);
    hn::Store(result_6, df, att_out + 6 * kNF);
    hn::Store(result_7, df, att_out + 7 * kNF);
    hn::Store(result_8, df, att_out + 8 * kNF);
    hn::Store(result_9, df, att_out + 9 * kNF);
    hn::Store(result_10, df, att_out + 10 * kNF);
    hn::Store(result_11, df, att_out + 11 * kNF);
    hn::Store(result_12, df, att_out + 12 * kNF);
    hn::Store(result_13, df, att_out + 13 * kNF);
    hn::Store(result_14, df, att_out + 14 * kNF);
    hn::Store(result_15, df, att_out + 15 * kNF);
  }
}

void CombineSplitTasksScalar(hwy::Span<const Tile148Params> params,
                             size_t tile_pos, size_t qkv_offset,
                             AttentionActivationsPtrs& activations) {
  float overall_m = params[0].end_state.row_states[tile_pos].max;
  float overall_d = params[0].end_state.row_states[tile_pos].d;
  float* HWY_RESTRICT att_out =
      activations.att_out.Row(0) + params[0].out_offsets[tile_pos] + qkv_offset;
  float result = att_out[0];
  for (size_t i = 1; i < params.size() && params[i].i_of_n > 0; ++i) {
    float m = params[i].end_state.row_states[tile_pos].max;
    float d = params[i].end_state.row_states[tile_pos].d;
    float new_m = std::max(overall_m, m);
    // Scale factor for existing total given the change in max.
    float old_scale = overall_d * std::exp(overall_m - new_m);
    // Scale factor for new group to add.
    float new_scale = d * std::exp(m - new_m);
    float new_d = old_scale + new_scale;
    float one_over_d = 1.0f / new_d;
    old_scale *= one_over_d;
    new_scale *= one_over_d;
    overall_m = new_m;
    overall_d = new_d;
    float* HWY_RESTRICT att_in = activations.att_out_reps.Row(0) +
                                 params[i].out_offsets[tile_pos] + qkv_offset;
    result *= old_scale;
    result += att_in[0] * new_scale;
  }
  att_out[0] = result;
}

// Recombines results from split tasks, activations.att_out_reps ->
// activations.att_out. Instead of repeatedly calling MultiplyByConstAndAdd,
// which reads/writes the sum each time, the result is kept entirely in
// registers, and the task is split into 16NF, 4NF, and NF chunks, so that there
// are enough registers to hold the intermediate results.
void CombineSplitTasks(size_t qkv_dim, uint32_t tile_factor,
                       AttentionActivationsPtrs& activations,
                       ThreadingContext& ctx) {
  GCPP_ZONE(ctx, 0, Zones::kFlashAttentionCombineSplit);
  using DF = hn::ScalableTag<float>;
  const DF df;
  const size_t kNF = hn::Lanes(df);
  uint32_t num_16 = qkv_dim / (16 * kNF);
  uint32_t num_4 = (qkv_dim - kNF * 16 * num_16) / (4 * kNF);
  uint32_t num_1 = (qkv_dim - kNF * (16 * num_16 + 4 * num_4)) / kNF;
  uint32_t num_0 = qkv_dim % kNF;
  uint32_t tasks_per_qkv = num_16 + num_4 + num_1 + num_0;
  ParallelFor(
      Parallelism::kFlat,
      activations.flash_params.size() * tasks_per_qkv * tile_factor, ctx,
      /*cluster_idx=*/0, Callers::kFlashAttention,
      [&](size_t p, size_t worker) {
        uint32_t tile = p / tasks_per_qkv;
        uint32_t p_idx =
            activations.flash_params[tile / tile_factor].split_index;
        const auto& param = activations.split_flash_params[p_idx];
        size_t remaining_params = activations.split_flash_params.size() - p_idx;
        tile %= tile_factor;
        if (tile >= param.v_tile_size) return;
        int32_t qkv_task = p % tasks_per_qkv;
        if (qkv_task < num_16) {
          uint32_t qkv_offset = qkv_task * 16 * kNF;
          CombineSplitTasks1416<16>(
              hwy::Span<const Tile148Params>(&param, remaining_params), tile,
              qkv_offset, activations);
        } else if (qkv_task < num_16 + num_4) {
          uint32_t qkv_offset = (num_16 * 16 + (qkv_task - num_16) * 4) * kNF;
          CombineSplitTasks1416<4>(
              hwy::Span<const Tile148Params>(&param, remaining_params), tile,
              qkv_offset, activations);
        } else if (qkv_task < num_16 + num_4 + num_1) {
          uint32_t qkv_offset =
              (num_16 * 16 + num_4 * 4 + (qkv_task - num_16 - num_4)) * kNF;
          CombineSplitTasks1416<1>(
              hwy::Span<const Tile148Params>(&param, remaining_params), tile,
              qkv_offset, activations);
        } else {
          uint32_t qkv_offset = (num_16 * 16 + num_4 * 4 + num_1) * kNF +
                                (qkv_task - num_16 - num_4 - num_1);
          CombineSplitTasksScalar(
              hwy::Span<const Tile148Params>(&param, remaining_params), tile,
              qkv_offset, activations);
        }
      });
}

// The nominal aim of attention is to combine 3 inputs Q[L,D], K[L,D], V[L,D]
// into a single output O[L,D].
// Conventional attention first computes A[L,L] = Q . KT
// followed by A = softmax(A) (over invididual rows).
// Then A is multiplied by V to get O[L,D].
// For each row of O, this takes a read of one row of Q L times, all of K,
// 3 write/reads of one row of A, read all of V, and read/write the one row of O
// L times. Ignoring the computation for now, and focusing just on memory,
// the one row of O takes L(4D+3) reads and L(D+3) writes.
// For the whole of Q, this is L^2(4D+3) reads and L^2(D+3) writes.
//
// Flash attention fuses these operations together, and operates on tiles of
// n Q rows x NF K positions, accumulated in n registers, where n is in
// {1, 4, 8} and NF is the number of float lanes in a register, being 16 for
// AVX3. This reduces the number of reads of Q by NF and reads of K by n. The
// softmax is converted to streaming form using the algorithm from:
// https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf,
// which eliminates the need to store A to memory. The accumulated Q.KT result
// is passed via the streaming softmax directly to the A.V step.
// To make the dot product computation more efficient, Q, K, and V are stored
// as BF16 and K is transposed to shape:
//   [seq_len / NF, layers * kv_heads * qkv_dim/2 * NF * 2], where the /2, *2
//   represents that pairs of qkv_dim elements are kept together to make best
//   use of BF16 dot product instructions, where each pair of adjacent BF16
//   values from Q and K are mul-added into a single F32 result.
//
// A further complication is that real attention is not as simple as documented
// in the paper and above. There are multiple query heads, differing KV, and
// different sequence lengths, and the difference between prefill and decode,
// so a lot of the work in FlashAttention is making sure that a collection of q
// rows with the same KV and sequence length are grouped together so that the
// largest possible tiles can be used. This is dealt with by the
// ComputeAndSplitFlashParams() function.
void FlashAttention(const size_t num_tokens, const size_t target_parallelism,
                    const size_t layer_idx, const MatPtr& query_norm_scale,
                    AttentionActivationsPtrs& activations, QBatch& qbatch,
                    ThreadingContext& ctx, AttentionImpl attention_impl) {
  GCPP_ZONE(ctx, 0, Zones::kFlashAttentionInclusive);
  RMSNormAndPositionalEncoding(num_tokens, qbatch, activations.q,
                               query_norm_scale, layer_idx, activations, ctx);
  const LayerConfig& layer_config = activations.config.layer_configs[layer_idx];
  const size_t qkv_dim = layer_config.qkv_dim;
  const size_t seq_len =
      static_cast<size_t>(activations.div_seq_len.GetDivisor());

  // Resolve KV cache layer index
  const size_t kv_layer_idx =
      (layer_config.kv_share_layer_idx >= 0)
          ? static_cast<size_t>(layer_config.kv_share_layer_idx)
          : layer_idx;

  using DF = hn::ScalableTag<float>;
  const DF df;
  const size_t kNF = hn::Lanes(df);
  // Compress q to q_bf.
  // TODO(rays): Move this into RMSNormAndPositionalEncoding().
  ParallelFor(
      Parallelism::kWithinCluster, activations.q.Rows(), ctx,
      /*cluster_idx=*/0, Callers::kFlashAttention,
      [&](size_t row, size_t worker) HWY_ATTR {
        CompressPerThread tls;
        const hn::ScalableTag<float> df;
        CompressTraits<BF16>::Compress(
            df, activations.q.Row(row), activations.q.Cols(), tls,
            MakeSpan(activations.q_bf.Row(row), activations.q_bf.Cols()), 0);
      });
  int tile_factor =
      ComputeAndSplitFlashParams(kNF, num_tokens, target_parallelism, layer_idx,
                                 activations, qbatch, ctx, attention_impl);
  auto& params = tile_factor >= 1 ? activations.split_flash_params
                                  : activations.flash_params;
  size_t num_tasks = params.size();

  // For each head/token/query, compute fused flash Q.K, softmax and weighted V.
  const auto func = [&](const size_t task, size_t worker) HWY_ATTR {
    GCPP_ZONE(ctx, worker, Zones::kFlashAttentionFlashAttention);
    auto& param = params[task];
    auto& kT_cache = qbatch.KV(param.qi_index).k_cache;
    const size_t kRoundedQkvDim = hwy::RoundUpTo(qkv_dim, kMaxBF16PerVector);
    MatPtrT<KV_t> kT("k_T_view", Extents2D(hwy::DivCeil(seq_len, 2 * kNF),
                                           kRoundedQkvDim * 2 * kNF));
    kT.SetPtr(kT_cache.Row(0) +
                  qbatch.KV(param.qi_index)
                      .cache->KOrVOffset(kv_layer_idx, param.kv_head, kNF),
              kT_cache.Stride());
    auto& vT_cache = qbatch.KV(param.qi_index).v_cache;
    MatPtrT<KV_t> vT("v_T_view", Extents2D(hwy::DivCeil(seq_len, 2 * kNF),
                                           kRoundedQkvDim * 2 * kNF));
    vT.SetPtr(vT_cache.Row(0) +
                  qbatch.KV(param.qi_index)
                      .cache->KOrVOffset(kv_layer_idx, param.kv_head, kNF),
              vT_cache.Stride());
    MatPtrT<float>& att_out =
        param.i_of_n == 0 ? activations.att_out : activations.att_out_reps;
    DispatchTileFlashAttention148(param, activations.q_bf, kT, vT, layer_idx,
                                  activations, att_out, qkv_dim, ctx, worker,
                                  attention_impl);
  };

  {
    PROFILER_ZONE("Gen.FlashAttention.ForkJoin");
    // Full parallelism is helpful, SmallParallelFor is insufficient.
    HierarchicalParallelFor(num_tasks, ctx, Callers::kFlashAttention, func);
  }
  if (tile_factor >= 1) {
    // Run the flash attention correction on the partial outputs.
    CombineSplitTasks(qkv_dim, tile_factor, activations, ctx);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace gcpp {
HWY_EXPORT(DispatchTileFlashAttention148);

void DispatchDispatchTileFlashAttention148(
    Tile148Params& params, const MatPtrT<BF16>& q, const MatPtrT<KV_t>& k,
    const MatPtrT<KV_t>& v, const size_t layer_idx,
    const AttentionActivationsPtrs& activations, MatPtrT<float>& att_out,
    size_t qkv_dim, ThreadingContext& ctx, const size_t worker,
    AttentionImpl attention_impl) {
  HWY_DYNAMIC_DISPATCH(DispatchTileFlashAttention148)(
      params, q, k, v, layer_idx, activations, att_out, qkv_dim, ctx, worker,
      attention_impl);
}

namespace {
// Transitional process-wide rollout toggles, defined once here (inside
// `HWY_ONCE`) so shared builds do not duplicate state across DSOs, and kept as
// independent relaxed atomics to avoid threading temporary knobs through public
// attention signatures or losing concurrent per-flag updates.
constinit std::atomic<bool> g_arm_int8_qk_tile32{false};
constinit std::atomic<bool> g_arm_int8_sv_contiguous{false};
constinit std::atomic<bool> g_arm_int8_single_pass_quant{false};
}  // namespace

ArmInt8FlashAttentionOpts GetArmInt8FlashAttentionOpts() {
  return {
      .qk_tile32 = g_arm_int8_qk_tile32.load(std::memory_order_relaxed),
      .sv_contiguous = g_arm_int8_sv_contiguous.load(std::memory_order_relaxed),
      .single_pass_quant =
          g_arm_int8_single_pass_quant.load(std::memory_order_relaxed),
  };
}

void SetArmInt8FlashAttentionOpts(const ArmInt8FlashAttentionOpts& opts) {
  g_arm_int8_qk_tile32.store(opts.qk_tile32, std::memory_order_relaxed);
  g_arm_int8_sv_contiguous.store(opts.sv_contiguous, std::memory_order_relaxed);
  g_arm_int8_single_pass_quant.store(opts.single_pass_quant,
                                     std::memory_order_relaxed);
}

void SetArmInt8QkTile32(bool enabled) {
  g_arm_int8_qk_tile32.store(enabled, std::memory_order_relaxed);
}

void SetArmInt8SvContiguous(bool enabled) {
  g_arm_int8_sv_contiguous.store(enabled, std::memory_order_relaxed);
}

void SetArmInt8SinglePassQuant(bool enabled) {
  g_arm_int8_single_pass_quant.store(enabled, std::memory_order_relaxed);
}

}  // namespace gcpp
#endif