// Include guard for non-SIMD code.
#ifndef THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_INL_H_
#define THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_INL_H_

#include <stddef.h>
#include <stdint.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "gemma/flash_attention.h"
#include "gemma/flash_attention_arm_opts.h"
#include "gemma/kv_cache.h"
#include "util/basics.h"
#include "util/threading_context.h"
#include "hwy/base.h"
#include "hwy/cache_control.h"

#endif  // THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_INL_H_

// Include guard for (potentially) SIMD code.
#if defined(THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_TOGGLE) == \
    defined(HWY_TARGET_TOGGLE)
#ifdef THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_TOGGLE
#undef THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_TOGGLE
#else
#define THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_TOGGLE
#endif

#include "compression/compress-inl.h"
#include "ops/matmul-inl.h"
#include "ops/ops-inl.h"
#include "hwy/contrib/math/fast_math-inl.h"

HWY_BEFORE_NAMESPACE();
namespace gcpp {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

constexpr size_t kArmBlockSizeBf16 = 128;
constexpr size_t kArmBlockSizeInt8 = 512;

struct TileAttentionGroupParams {
  size_t smallest_start_pos;
  size_t largest_last_pos;
  size_t num_loops;
  size_t position;
  float one_over_cap;
  float max_v_scale;
  hwy::AlignedVector<size_t> pos_data;
  hwy::Span<size_t> min_start_pos_per_group;
  hwy::Span<size_t> max_start_pos_per_group;
  hwy::Span<size_t> min_last_pos_per_group;
  hwy::Span<size_t> max_last_pos_per_group;
  std::vector<MatPtrT<float>> att_out_per_query;

  TileAttentionGroupParams(size_t q_count, size_t kNumQueriesPerLoop,
                           size_t step_size,
                           hwy::Span<const size_t> start_pos_per_query,
                           hwy::Span<const size_t> last_pos_per_query,
                           float att_cap, MatPtrT<float>& att_out,
                           bool create_att_out_per_query = false) {
    smallest_start_pos = std::numeric_limits<size_t>::max();
    largest_last_pos = std::numeric_limits<size_t>::min();
    for (size_t i = 0; i < start_pos_per_query.size(); ++i) {
      smallest_start_pos = std::min(smallest_start_pos, start_pos_per_query[i]);
      largest_last_pos = std::max(largest_last_pos, last_pos_per_query[i]);
    }
    num_loops = hwy::DivCeil(q_count, kNumQueriesPerLoop);

    pos_data.resize(num_loops * 4);
    min_start_pos_per_group = hwy::Span<size_t>(pos_data.data(), num_loops);
    max_start_pos_per_group =
        hwy::Span<size_t>(pos_data.data() + num_loops, num_loops);
    min_last_pos_per_group =
        hwy::Span<size_t>(pos_data.data() + 2 * num_loops, num_loops);
    max_last_pos_per_group =
        hwy::Span<size_t>(pos_data.data() + 3 * num_loops, num_loops);

    for (size_t i = 0; i < num_loops; ++i) {
      size_t min_start = std::numeric_limits<size_t>::max();
      size_t max_start = 0;
      size_t min_last = std::numeric_limits<size_t>::max();
      size_t max_last = 0;
      for (size_t j = 0; j < kNumQueriesPerLoop; ++j) {
        if (i * kNumQueriesPerLoop + j < q_count) {
          size_t q_idx = i * kNumQueriesPerLoop + j;
          min_start = std::min(min_start, start_pos_per_query[q_idx]);
          max_start = std::max(max_start, start_pos_per_query[q_idx]);
          min_last = std::min(min_last, last_pos_per_query[q_idx]);
          max_last = std::max(max_last, last_pos_per_query[q_idx]);
        }
      }
      min_start_pos_per_group[i] = min_start;
      max_start_pos_per_group[i] = max_start;
      min_last_pos_per_group[i] = min_last;
      max_last_pos_per_group[i] = max_last;
    }

    constexpr int kTileSize = gcpp::KVCache::kTileSize;
    const size_t base_pos =
        smallest_start_pos - (smallest_start_pos % kTileSize);
    const size_t rem = smallest_start_pos % kTileSize;
    const size_t num_skipped_sub_tiles = rem / step_size;
    position = base_pos + num_skipped_sub_tiles * step_size;
    one_over_cap = att_cap > 0.0f ? 1.0f / att_cap : 0.0f;
    max_v_scale = 1.0f;

    if (create_att_out_per_query) {
      const size_t qkv_dim = att_out.Cols();
      att_out_per_query.reserve(num_loops);
      for (size_t i = 0; i < num_loops; ++i) {
        att_out_per_query.emplace_back("att_out",
                                       Extents2D(kNumQueriesPerLoop, qkv_dim));
        att_out_per_query.back().SetPtr(att_out.Row(i * kNumQueriesPerLoop),
                                        att_out.Stride());
      }
    }
  }
};

template <size_t kRegBytes, class D, typename T>
HWY_INLINE hn::Vec<D> LoadAndDuplicateQueries(D d,
                                              const T* HWY_RESTRICT q_ptr) {
  if constexpr (kRegBytes <= 16) {
    return hn::LoadU(d, q_ptr);
  } else {
    return hn::LoadDup128(d, q_ptr);
  }
}

template <int kNumQueries, class D_ACC, class V_ACC, class V_IN, class LoadA,
          class V_A = decltype(std::declval<LoadA>()(0))>
HWY_INLINE void Accumulate4x4Grid(D_ACC d_acc, LoadA load_A, V_IN B0, V_IN B1,
                                  V_IN B2, V_IN B3, V_ACC& acc00, V_ACC& acc01,
                                  V_ACC& acc02, V_ACC& acc03, V_ACC& acc10,
                                  V_ACC& acc11, V_ACC& acc12, V_ACC& acc13,
                                  V_ACC& acc20, V_ACC& acc21, V_ACC& acc22,
                                  V_ACC& acc23, V_ACC& acc30, V_ACC& acc31,
                                  V_ACC& acc32, V_ACC& acc33) {
  if constexpr (kNumQueries >= 1) {
    const V_A A = load_A(0);
    acc00 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B0, acc00);
    acc01 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B1, acc01);
    acc02 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B2, acc02);
    acc03 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B3, acc03);
  }
  if constexpr (kNumQueries >= 3) {
    const V_A A = load_A(1);
    acc10 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B0, acc10);
    acc11 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B1, acc11);
    acc12 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B2, acc12);
    acc13 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B3, acc13);
  }
  if constexpr (kNumQueries >= 5) {
    const V_A A = load_A(2);
    acc20 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B0, acc20);
    acc21 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B1, acc21);
    acc22 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B2, acc22);
    acc23 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B3, acc23);
  }
  if constexpr (kNumQueries >= 7) {
    const V_A A = load_A(3);
    acc30 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B0, acc30);
    acc31 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B1, acc31);
    acc32 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B2, acc32);
    acc33 = PerBlock2x2MatMulMaybeEmulate(d_acc, A, B3, acc33);
  }
}

template <int kNumQueries, size_t kRegBytes, typename T_IN, typename DF,
          typename VF>
HWY_INLINE void QDotKTilexUpTo8MatrixAccumulation(
    DF df, const T_IN* HWY_RESTRICT q_group, const T_IN* tile_base,
    size_t current_pos, size_t qkv_dim, size_t stride_q, VF& C00, VF& C01,
    VF& C02, VF& C03, VF& C10, VF& C11, VF& C12, VF& C13, VF& C20, VF& C21,
    VF& C22, VF& C23, VF& C30, VF& C31, VF& C32, VF& C33) {
  using D_ACC = hwy::If<IsInt8<T_IN>(), hn::Repartition<int32_t, DF>, DF>;
  const D_ACC d_acc;
  using V_ACC = hn::Vec<D_ACC>;

  V_ACC acc00 = hn::Zero(d_acc), acc01 = hn::Zero(d_acc),
        acc02 = hn::Zero(d_acc), acc03 = hn::Zero(d_acc);
  V_ACC acc10 = hn::Zero(d_acc), acc11 = hn::Zero(d_acc),
        acc12 = hn::Zero(d_acc), acc13 = hn::Zero(d_acc);
  V_ACC acc20 = hn::Zero(d_acc), acc21 = hn::Zero(d_acc),
        acc22 = hn::Zero(d_acc), acc23 = hn::Zero(d_acc);
  V_ACC acc30 = hn::Zero(d_acc), acc31 = hn::Zero(d_acc),
        acc32 = hn::Zero(d_acc), acc33 = hn::Zero(d_acc);

  using D_INPUT = hn::Repartition<T_IN, DF>;
  const D_INPUT d_input;
  using VecInput = hn::Vec<D_INPUT>;

  constexpr size_t kStepSize = kRegBytes / sizeof(T_IN);
  constexpr size_t step_size = kStepSize;
  HWY_LANES_CONSTEXPR size_t ch_step = IsInt8<T_IN>() ? 8 : 4;

  // Variables for BF16 path
  const T_IN* k_ptr0_bf16 = nullptr;
  const T_IN* k_ptr1_bf16 = nullptr;
  const T_IN* k_ptr2_bf16 = nullptr;
  const T_IN* k_ptr3_bf16 = nullptr;
  size_t ch_base_k = 0;
  size_t ch_base_q = 0;

  if constexpr (!IsInt8<T_IN>()) {
    if constexpr (kStepSize == 32) {
      k_ptr0_bf16 = tile_base + 0;
      k_ptr1_bf16 = tile_base + 32;
      k_ptr2_bf16 = tile_base + 64;
      k_ptr3_bf16 = tile_base + 96;
    } else if constexpr (kStepSize == 16) {
      const size_t g0 = (current_pos / 8) % 4;
      k_ptr0_bf16 = tile_base + g0 * 32;
      k_ptr1_bf16 = tile_base + (g0 + 1) * 32;
    } else {  // kStepSize == 8
      const size_t g0 = (current_pos / 8) % 4;
      k_ptr0_bf16 = tile_base + g0 * 32;
    }
  }

  for (size_t ch_base = 0; ch_base < qkv_dim; ch_base += ch_step) {
    VecInput B0, B1, B2, B3;

    if constexpr (IsInt8<T_IN>()) {
      // INT8 Path: 8x8 block layout
      const size_t token_in_tile = current_pos % 32;
      const T_IN* k_ptr = tile_base + ch_base * 32 + token_in_tile * 8;

      B0 = hn::LoadU(d_input, k_ptr + 0 * step_size);
      B1 = hn::LoadU(d_input, k_ptr + 1 * step_size);
      B2 = hn::LoadU(d_input, k_ptr + 2 * step_size);
      B3 = hn::LoadU(d_input, k_ptr + 3 * step_size);
    } else {
      // BF16 Path: original loading logic
      if constexpr (kStepSize == 32) {  // 512-bit native path
        B0 = hn::LoadU(d_input, k_ptr0_bf16 + ch_base_k);
        B1 = hn::LoadU(d_input, k_ptr1_bf16 + ch_base_k);
        B2 = hn::LoadU(d_input, k_ptr2_bf16 + ch_base_k);
        B3 = hn::LoadU(d_input, k_ptr3_bf16 + ch_base_k);
      } else if constexpr (kStepSize == 16) {  // 256-bit fallback path
        B0 = hn::LoadU(d_input, k_ptr0_bf16 + ch_base_k);
        B1 = hn::LoadU(d_input, k_ptr0_bf16 + ch_base_k + 16);
        B2 = hn::LoadU(d_input, k_ptr1_bf16 + ch_base_k);
        B3 = hn::LoadU(d_input, k_ptr1_bf16 + ch_base_k + 16);
      } else {  // kStepSize == 8 (128-bit fallback path)
        B0 = hn::LoadU(d_input, k_ptr0_bf16 + ch_base_k);
        B1 = hn::LoadU(d_input, k_ptr0_bf16 + ch_base_k + 8);
        B2 = hn::LoadU(d_input, k_ptr0_bf16 + ch_base_k + 16);
        B3 = hn::LoadU(d_input, k_ptr0_bf16 + ch_base_k + 24);
      }

      ch_base_k += ch_step * 32;
    }

    auto load_A = [&](size_t idx) HWY_ATTR {
      return LoadAndDuplicateQueries<kRegBytes>(
          d_input, q_group + idx * 2 * stride_q + ch_base_q);
    };

    Accumulate4x4Grid<kNumQueries>(
        d_acc, load_A, B0, B1, B2, B3, acc00, acc01, acc02, acc03, acc10, acc11,
        acc12, acc13, acc20, acc21, acc22, acc23, acc30, acc31, acc32, acc33);

    ch_base_q += ch_step * 2;
  }

  auto convert_and_reduce = [&](VF& C, V_ACC acc) HWY_ATTR {
    if constexpr (!IsInt8<T_IN>()) {
      C = acc;
    } else {
      C = hn::ConvertTo(df, acc);
    }
  };

  convert_and_reduce(C00, acc00);
  convert_and_reduce(C01, acc01);
  convert_and_reduce(C02, acc02);
  convert_and_reduce(C03, acc03);
  convert_and_reduce(C10, acc10);
  convert_and_reduce(C11, acc11);
  convert_and_reduce(C12, acc12);
  convert_and_reduce(C13, acc13);
  convert_and_reduce(C20, acc20);
  convert_and_reduce(C21, acc21);
  convert_and_reduce(C22, acc22);
  convert_and_reduce(C23, acc23);
  convert_and_reduce(C30, acc30);
  convert_and_reduce(C31, acc31);
  convert_and_reduce(C32, acc32);
  convert_and_reduce(C33, acc33);
}

// Symmetrical VLA Implementation
template <class DF, class V>
HWY_INLINE V ConcatLowerLower_VLA(DF df, V q1, V q0) {
  using D64 = hn::Repartition<uint64_t, DF>;
  const D64 d64;
  auto q0_64 = hn::BitCast(d64, q0);
  auto q1_64 = hn::BitCast(d64, q1);
  auto interleaved = hn::ConcatEven(d64, q1_64, q0_64);
  return hn::BitCast(df, interleaved);
}

template <class DF, class V>
HWY_INLINE V ConcatUpperUpper_VLA(DF df, V q1, V q0) {
  using D64 = hn::Repartition<uint64_t, DF>;
  const D64 d64;
  auto q0_64 = hn::BitCast(d64, q0);
  auto q1_64 = hn::BitCast(d64, q1);
  auto interleaved = hn::ConcatOdd(d64, q1_64, q0_64);
  return hn::BitCast(df, interleaved);
}

// Loads BF16 elements from a possibly byte-aligned pointer. Loading via
// `LoadNonElementAligned` avoids forming a misaligned `bfloat16_t*`, whose
// member access (`&p->bits`) inside Highway's BF16 LoadU traps under UBSan
// alignment checks.
template <class DBF>
HWY_INLINE hn::Vec<DBF> LoadUnalignedBF16(DBF dbf,
                                          const int8_t* HWY_RESTRICT ptr) {
  static_assert(hwy::IsSame<hn::TFromD<DBF>, hwy::bfloat16_t>());
  return LoadNonElementAligned(dbf, ptr, /*offset_in_packed=*/0);
}

struct GroupInfo {
  // Byte pointer to BF16 V scales; KV tiles may be only byte-aligned.
  const int8_t* v_scales;
  const int8_t* v_tile_base;
  size_t token_in_tile;
};

// Minimum block maximum scaled weight below which quantized weights are zeroed
// instead of dividing by a near-zero scale.
constexpr float kMinScaledWeightCutoff = 1e-30f;

template <class DF_T, class DBF_T>
HWY_INLINE void QuantizeAndPackSoftmaxProbs(
    DF_T df, DBF_T dbf, size_t q_base_idx, size_t actual_q_count,
    size_t actual_block_size, size_t qkv_dim,
    const float* HWY_RESTRICT q_scales_new,
    const float* HWY_RESTRICT softmax_buf, const GroupInfo* group_infos,
    uint8_t* HWY_RESTRICT q_weights_buf, float* HWY_RESTRICT w_scales_buf) {
  namespace hn = hwy::HWY_NAMESPACE;
  const hn::Full128<float> df_4;
  const hn::Full128<hwy::bfloat16_t> dbf8;
  const hn::Full128<int16_t> di16_8;
  const hn::Full128<uint8_t> du8_16;

  using VF4 = hn::Vec<decltype(df_4)>;
  using VBF8 = hn::Vec<decltype(dbf8)>;
  using VI16_8 = hn::Vec<decltype(di16_8)>;
  using VU8_16 = hn::Vec<decltype(du8_16)>;
  using VI32 = hn::Vec<hn::Repartition<int32_t, decltype(df_4)>>;

  const size_t num_groups = actual_block_size / 8;
  const size_t num_qp = 4;
  constexpr size_t kBlockSize = kArmBlockSizeInt8;

  // Process 2 queries at a time to reduce L1 working set and avoid large macros
  HWY_ALIGN float w_buf[2 * kBlockSize];

  for (size_t qp = 0; qp < num_qp; ++qp) {
    size_t q0 = qp * 2;
    size_t q1 = q0 + 1;

    VF4 max_val0 = hn::Zero(df_4);
    VF4 max_val1 = hn::Zero(df_4);

    float q0_scale = (q0 < actual_q_count) ? q_scales_new[q0] : 0.0f;
    float q1_scale = (q1 < actual_q_count) ? q_scales_new[q1] : 0.0f;
    const VF4 q0_scale_vec = hn::Set(df_4, q0_scale);
    const VF4 q1_scale_vec = hn::Set(df_4, q1_scale);

    // Fallback to safe memory block (multiplied by 0.0 later) to avoid
    // out-of-bounds branches
    const float* softmax_q0 = (q0 < actual_q_count)
                                  ? softmax_buf + (q_base_idx + q0) * kBlockSize
                                  : softmax_buf;
    const float* softmax_q1 = (q1 < actual_q_count)
                                  ? softmax_buf + (q_base_idx + q1) * kBlockSize
                                  : softmax_buf;

    // Pass 1: Compute final unquantized weights w = softmax * q_scale *
    // v_scale, and find max
    for (size_t g = 0; g < num_groups; ++g) {
      const auto& gi = group_infos[g];
      const VBF8 v_scale_bf16 = LoadUnalignedBF16(
          dbf8, gi.v_scales + gi.token_in_tile * sizeof(hwy::bfloat16_t));
      const VF4 v_scale_f_lo = hn::PromoteLowerTo(df_4, v_scale_bf16);
      const VF4 v_scale_f_hi = hn::PromoteUpperTo(df_4, v_scale_bf16);

      // Query 0
      const VF4 s0_lo = hn::LoadU(df_4, softmax_q0 + g * 8);
      const VF4 s0_hi = hn::LoadU(df_4, softmax_q0 + g * 8 + 4);
      const VF4 qv0_lo = hn::Mul(q0_scale_vec, v_scale_f_lo);
      const VF4 qv0_hi = hn::Mul(q0_scale_vec, v_scale_f_hi);
      const VF4 w0_lo = hn::Mul(s0_lo, qv0_lo);
      const VF4 w0_hi = hn::Mul(s0_hi, qv0_hi);
      max_val0 = hn::Max(max_val0, hn::Max(w0_lo, w0_hi));
      hn::StoreU(w0_lo, df_4, w_buf + g * 8);
      hn::StoreU(w0_hi, df_4, w_buf + g * 8 + 4);

      // Query 1
      const VF4 s1_lo = hn::LoadU(df_4, softmax_q1 + g * 8);
      const VF4 s1_hi = hn::LoadU(df_4, softmax_q1 + g * 8 + 4);
      const VF4 qv1_lo = hn::Mul(q1_scale_vec, v_scale_f_lo);
      const VF4 qv1_hi = hn::Mul(q1_scale_vec, v_scale_f_hi);
      const VF4 w1_lo = hn::Mul(s1_lo, qv1_lo);
      const VF4 w1_hi = hn::Mul(s1_hi, qv1_hi);
      max_val1 = hn::Max(max_val1, hn::Max(w1_lo, w1_hi));
      hn::StoreU(w1_lo, df_4, w_buf + kBlockSize + g * 8);
      hn::StoreU(w1_hi, df_4, w_buf + kBlockSize + g * 8 + 4);
    }

    float global_max0 = hn::ReduceMax(df_4, max_val0);
    float global_max1 = hn::ReduceMax(df_4, max_val1);

    w_scales_buf[q0] = global_max0 / 255.0f;
    w_scales_buf[q1] = global_max1 / 255.0f;

    float inv_scale0 =
        (global_max0 > kMinScaledWeightCutoff) ? 255.0f / global_max0 : 0.0f;
    float inv_scale1 =
        (global_max1 > kMinScaledWeightCutoff) ? 255.0f / global_max1 : 0.0f;

    const VF4 inv_vec0 = hn::Set(df_4, inv_scale0);
    const VF4 inv_vec1 = hn::Set(df_4, inv_scale1);

    // Pass 2: Finalize quantization & packed formatting
    for (size_t g = 0; g < num_groups; ++g) {
      // Query 0
      const VF4 w0_lo = hn::LoadU(df_4, w_buf + g * 8);
      const VF4 w0_hi = hn::LoadU(df_4, w_buf + g * 8 + 4);
      const VI32 w0_lo_i32 = hn::NearestInt(hn::Mul(w0_lo, inv_vec0));
      const VI32 w0_hi_i32 = hn::NearestInt(hn::Mul(w0_hi, inv_vec0));
      const VI16_8 w0_i16 = hn::OrderedDemote2To(di16_8, w0_lo_i32, w0_hi_i32);

      // Query 1
      const VF4 w1_lo = hn::LoadU(df_4, w_buf + kBlockSize + g * 8);
      const VF4 w1_hi = hn::LoadU(df_4, w_buf + kBlockSize + g * 8 + 4);
      const VI32 w1_lo_i32 = hn::NearestInt(hn::Mul(w1_lo, inv_vec1));
      const VI32 w1_hi_i32 = hn::NearestInt(hn::Mul(w1_hi, inv_vec1));
      const VI16_8 w1_i16 = hn::OrderedDemote2To(di16_8, w1_lo_i32, w1_hi_i32);

      // Write tightly grouped chunk for the native HW path to ingest directly
      const VU8_16 w_u8_16 = hn::OrderedDemote2To(du8_16, w0_i16, w1_i16);
      uint8_t* dst = q_weights_buf + g * (num_qp * 16) + qp * 16;
      hn::StoreU(w_u8_16, du8_16, dst);
    }
  }
}

// Scales the old accumulator values in `att_out`.
HWY_INLINE void ScaleAttOutQueriesInt8(size_t q_base_idx, size_t num_queries,
                                       size_t qkv_dim,
                                       const float* HWY_RESTRICT scales_old,
                                       float* HWY_RESTRICT att_out,
                                       size_t att_out_stride) {
  using DF4 = hn::Full128<float>;
  const DF4 df4;
  using VF4 = hn::Vec<DF4>;
  for (size_t q = 0; q < num_queries; ++q) {
    float* HWY_RESTRICT out = att_out + (q_base_idx + q) * att_out_stride;
    const VF4 s = hn::Set(df4, scales_old[q]);
    for (size_t d = 0; d < qkv_dim; d += 4) {
      const VF4 old = hn::LoadU(df4, out + d);
      hn::StoreU(hn::Mul(old, s), df4, out + d);
    }
  }
}

template <int kNumQueries>
HWY_INLINE void TileFlashAttentionSVBlockInt8(
    size_t q_base_idx, size_t qkv_dim, const float* HWY_RESTRICT scales_old,
    float* HWY_RESTRICT att_out, size_t att_out_stride,
    const GroupInfo* group_infos, size_t num_groups,
    const uint8_t* HWY_RESTRICT q_weights_pre,
    const float* HWY_RESTRICT w_scales_pre) {
  namespace hn = hwy::HWY_NAMESPACE;
  using DI8 = hn::Full128<int8_t>;
  const DI8 di8;
  using VI8 = hn::Vec<DI8>;

  using DU8 = hn::Full128<uint8_t>;
  const DU8 du8;

  using DI32 = hn::Full128<int32_t>;
  const DI32 di32;
  using VI32 = hn::Vec<DI32>;

  using DF4 = hn::Full128<float>;
  const DF4 df4;
  using VF4 = hn::Vec<DF4>;

  // 1. Scale the old accumulator values in att_out
  ScaleAttOutQueriesInt8(q_base_idx, kNumQueries, qkv_dim, scales_old, att_out,
                         att_out_stride);

  // 2. Loop over channel groups (each group has 8 channels)
  for (size_t ch_base = 0; ch_base < qkv_dim; ch_base += 8) {
    size_t ch_g = ch_base / 8;

    // Initialize accumulators: up to 4 query pairs x 4 channel pairs
    VI32 acc00 = hn::Zero(di32), acc01 = hn::Zero(di32), acc02 = hn::Zero(di32),
         acc03 = hn::Zero(di32);
    VI32 acc10 = hn::Zero(di32), acc11 = hn::Zero(di32), acc12 = hn::Zero(di32),
         acc13 = hn::Zero(di32);
    VI32 acc20 = hn::Zero(di32), acc21 = hn::Zero(di32), acc22 = hn::Zero(di32),
         acc23 = hn::Zero(di32);
    VI32 acc30 = hn::Zero(di32), acc31 = hn::Zero(di32), acc32 = hn::Zero(di32),
         acc33 = hn::Zero(di32);

    // 3. Accumulate over steps in int32
    for (size_t g = 0; g < num_groups; ++g) {
      const auto& gi = group_infos[g];
      size_t tg8 = gi.token_in_tile / 8;
      const int8_t* v_ptr = gi.v_tile_base + (ch_g * 4 + tg8) * 64;

      // Pre-load V values for the 4 channel pairs
      VI8 B0 = hn::LoadU(di8, v_ptr + 0 * 16);
      VI8 B1 = hn::LoadU(di8, v_ptr + 1 * 16);
      VI8 B2 = hn::LoadU(di8, v_ptr + 2 * 16);
      VI8 B3 = hn::LoadU(di8, v_ptr + 3 * 16);

      // Load Q weights and accumulate (reused across channel groups).
      // The writers (`QuantizeAndPackSoftmaxProbs` and
      // `UpdateOnlineSoftmaxSinglePassInt8Opt`) always use a stride of 64 bytes
      // (4 query pairs) regardless of kNumQueries.
      const uint8_t* q_w_ptr = q_weights_pre + g * 64;

      auto load_A = [&](size_t idx)
                        HWY_ATTR { return hn::LoadU(du8, q_w_ptr + idx * 16); };

      Accumulate4x4Grid<kNumQueries>(di32, load_A, B0, B1, B2, B3, acc00, acc01,
                                     acc02, acc03, acc10, acc11, acc12, acc13,
                                     acc20, acc21, acc22, acc23, acc30, acc31,
                                     acc32, acc33);
    }

    // 4. Dequantize and write back
    auto dequant_and_store = [&](size_t qp, VI32 acc0, VI32 acc1, VI32 acc2,
                                 VI32 acc3) HWY_ATTR {
      size_t q0 = qp * 2;
      size_t q1 = q0 + 1;

      float sq0 = w_scales_pre[q0];
      float sq1 = (q1 < kNumQueries) ? w_scales_pre[q1] : 0.0f;

      alignas(16) float s_arr[4] = {sq0, sq0, sq1, sq1};
      VF4 scale_vec = hn::LoadU(df4, s_arr);

      VF4 C0_f = hn::Mul(hn::ConvertTo(df4, acc0), scale_vec);
      VF4 C1_f = hn::Mul(hn::ConvertTo(df4, acc1), scale_vec);
      VF4 C2_f = hn::Mul(hn::ConvertTo(df4, acc2), scale_vec);
      VF4 C3_f = hn::Mul(hn::ConvertTo(df4, acc3), scale_vec);

      // Reconstruct contiguous float channel vectors
      VF4 Q0_lo = ConcatLowerLower_VLA(df4, C1_f, C0_f);
      VF4 Q0_hi = ConcatLowerLower_VLA(df4, C3_f, C2_f);
      VF4 Q1_lo = ConcatUpperUpper_VLA(df4, C1_f, C0_f);
      VF4 Q1_hi = ConcatUpperUpper_VLA(df4, C3_f, C2_f);

      if (q0 < kNumQueries) {
        float* out = att_out + (q_base_idx + q0) * att_out_stride + ch_base;
        hn::StoreU(hn::Add(hn::LoadU(df4, out + 0), Q0_lo), df4, out + 0);
        hn::StoreU(hn::Add(hn::LoadU(df4, out + 4), Q0_hi), df4, out + 4);
      }
      if (q1 < kNumQueries) {
        float* out = att_out + (q_base_idx + q1) * att_out_stride + ch_base;
        hn::StoreU(hn::Add(hn::LoadU(df4, out + 0), Q1_lo), df4, out + 0);
        hn::StoreU(hn::Add(hn::LoadU(df4, out + 4), Q1_hi), df4, out + 4);
      }
    };

    if constexpr (kNumQueries >= 1) {
      dequant_and_store(0, acc00, acc01, acc02, acc03);
    }
    if constexpr (kNumQueries >= 3) {
      dequant_and_store(1, acc10, acc11, acc12, acc13);
    }
    if constexpr (kNumQueries >= 5) {
      dequant_and_store(2, acc20, acc21, acc22, acc23);
    }
    if constexpr (kNumQueries >= 7) {
      dequant_and_store(3, acc30, acc31, acc32, acc33);
    }
  }
}

template <int kNumQueries, size_t kRegBytes,
          typename DF_T = hn::CappedTag<float, kRegBytes / sizeof(float)>,
          typename DBF_T = hn::Repartition<hwy::bfloat16_t, DF_T>,
          typename KV_T>
HWY_INLINE void TileFlashAttentionSVBlockBF16(
    size_t q_base_idx, const KV_T* const* HWY_RESTRICT block_tiles,
    size_t actual_steps, size_t qkv_dim, const float* HWY_RESTRICT scales_old,
    const float* HWY_RESTRICT q_scales_new,
    const float* HWY_RESTRICT softmax_buf, float* HWY_RESTRICT att_out,
    size_t att_out_stride) {
  namespace hn = hwy::HWY_NAMESPACE;
  using BF16 = hwy::bfloat16_t;
  const DF_T df;
  const DBF_T dbf;
  const hn::FixedTag<float, 4> df4;
  using VBF = hn::Vec<DBF_T>;
  using VF = hn::Vec<DF_T>;
  using VF4 = hn::Vec<decltype(df4)>;

  constexpr size_t kBf16Lanes = kRegBytes / sizeof(BF16);
  constexpr size_t kBlockSize = kArmBlockSizeBf16;

  constexpr size_t kTileSize = KVCache::kTileSize;

  // Pre-pack Q into BF16 to avoid scaling and demoting in the inner loop.
  constexpr size_t kNumPackedVectors = ((kNumQueries + 1) / 2) * 2;
  // Remove the redundant MaxLanes multiplier to reduce stack usage by up to
  // 32x.
  HWY_ALIGN BF16 q_packed[kBlockSize * kNumPackedVectors];

  for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
    auto load_scaled_q = [&](size_t qp, VF& v0, VF& v1) HWY_ATTR {
      const float* ptr =
          softmax_buf + (q_base_idx + qp) * kBlockSize + step_idx * kBf16Lanes;
      VF qs = hn::Set(df, q_scales_new[qp]);
      v0 = hn::Mul(hn::LoadU(df, ptr + 0), qs);
      v1 = hn::Mul(hn::LoadU(df, ptr + hn::Lanes(df)), qs);
    };

    VF q0_l = hn::Zero(df), q0_h = hn::Zero(df), q1_l = hn::Zero(df),
       q1_h = hn::Zero(df);
    VF q2_l = hn::Zero(df), q2_h = hn::Zero(df), q3_l = hn::Zero(df),
       q3_h = hn::Zero(df);
    VF q4_l = hn::Zero(df), q4_h = hn::Zero(df), q5_l = hn::Zero(df),
       q5_h = hn::Zero(df);
    VF q6_l = hn::Zero(df), q6_h = hn::Zero(df), q7_l = hn::Zero(df),
       q7_h = hn::Zero(df);

    if constexpr (kNumQueries >= 1) load_scaled_q(0, q0_l, q0_h);
    if constexpr (kNumQueries >= 2) load_scaled_q(1, q1_l, q1_h);
    if constexpr (kNumQueries >= 3) load_scaled_q(2, q2_l, q2_h);
    if constexpr (kNumQueries >= 4) load_scaled_q(3, q3_l, q3_h);
    if constexpr (kNumQueries >= 5) load_scaled_q(4, q4_l, q4_h);
    if constexpr (kNumQueries >= 6) load_scaled_q(5, q5_l, q5_h);
    if constexpr (kNumQueries >= 7) load_scaled_q(6, q6_l, q6_h);
    if constexpr (kNumQueries >= 8) load_scaled_q(7, q7_l, q7_h);

    auto pack_and_store_pair = [&](size_t pair_idx, VF ql0, VF qh0, VF ql1,
                                   VF qh1) HWY_ATTR {
      BF16* dst = q_packed + step_idx * kNumPackedVectors * kBf16Lanes +
                  pair_idx * 2 * kBf16Lanes;
      using D64 = hn::Repartition<uint64_t, DBF_T>;
      const D64 d64;
      using dbf_half_t = hn::Half<DBF_T>;
      const dbf_half_t dbf_half;

      auto ql0_bf = hn::DemoteTo(dbf_half, ql0);
      auto ql1_bf = hn::DemoteTo(dbf_half, ql1);

      auto qh0_bf = hn::DemoteTo(dbf_half, qh0);
      auto qh1_bf = hn::DemoteTo(dbf_half, qh1);

      hn::Vec<DBF_T> A0, A1;
      if constexpr (kRegBytes > 16) {
        // Interleave 64-bit blocks of Q0 and Q1 across the whole vector.
        const auto q0_bf = hn::Combine(dbf, qh0_bf, ql0_bf);
        const auto q1_bf = hn::Combine(dbf, qh1_bf, ql1_bf);

        const auto q0_64 = hn::BitCast(d64, q0_bf);
        const auto q1_64 = hn::BitCast(d64, q1_bf);

        A0 = hn::BitCast(dbf, hn::InterleaveWholeLower(d64, q0_64, q1_64));
        A1 = hn::BitCast(dbf, hn::InterleaveWholeUpper(d64, q0_64, q1_64));
      } else {
        A0 = hn::Combine(dbf, ql1_bf, ql0_bf);
        A1 = hn::Combine(dbf, qh1_bf, qh0_bf);
      }

      hn::StoreU(A0, dbf, dst + 0);
      hn::StoreU(A1, dbf, dst + kBf16Lanes);
    };

    if constexpr (kNumQueries >= 1)
      pack_and_store_pair(0, q0_l, q0_h, q1_l, q1_h);
    if constexpr (kNumQueries >= 3)
      pack_and_store_pair(1, q2_l, q2_h, q3_l, q3_h);
    if constexpr (kNumQueries >= 5)
      pack_and_store_pair(2, q4_l, q4_h, q5_l, q5_h);
    if constexpr (kNumQueries >= 7)
      pack_and_store_pair(3, q6_l, q6_h, q7_l, q7_h);
  }

  // Step-Dependent Pre-computation
  const BF16* step_q_ptrs[kBlockSize / 8];
  const BF16* step_v_tiles[kBlockSize / 8];
  size_t step_offsets_even[kBlockSize / 8];
  size_t step_offsets_odd[kBlockSize / 8];

  for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
    step_q_ptrs[step_idx] =
        q_packed + step_idx * kNumPackedVectors * kBf16Lanes;
    // Blocks start on tile boundaries, so the step's tile and in-tile offset
    // follow from its offset within the block.
    const size_t token_in_block = step_idx * kBf16Lanes;
    // V follows K^T in each tile.
    step_v_tiles[step_idx] =
        HWY_RCAST_ALIGNED(const BF16*, block_tiles[token_in_block / kTileSize] +
                                           qkv_dim * kTileSize);
    size_t t = token_in_block % kTileSize;
    size_t t_odd = t + kBf16Lanes / 2;
    step_offsets_even[step_idx] = (t / 16) * 64 + ((t % 16) / 4) * 8;
    step_offsets_odd[step_idx] = (t_odd / 16) * 64 + ((t_odd % 16) / 4) * 8;
  }

  for (size_t ch_base = 0; ch_base < qkv_dim; ch_base += 8) {
    // Initialize accumulators to 0
    VF C00 = hn::Zero(df), C01 = hn::Zero(df), C02 = hn::Zero(df),
       C03 = hn::Zero(df);
    VF C10 = hn::Zero(df), C11 = hn::Zero(df), C12 = hn::Zero(df),
       C13 = hn::Zero(df);
    VF C20 = hn::Zero(df), C21 = hn::Zero(df), C22 = hn::Zero(df),
       C23 = hn::Zero(df);
    VF C30 = hn::Zero(df), C31 = hn::Zero(df), C32 = hn::Zero(df),
       C33 = hn::Zero(df);

    size_t ch_g = ch_base / 4;
    size_t v_offset = ch_g * 128;
    size_t v_next_offset = v_offset + 128;

    for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
      // Retrieve pre-computed values
      const BF16* q_ptr = step_q_ptrs[step_idx];
      const BF16* v_tile_b_curr = step_v_tiles[step_idx];
      size_t offset_even = step_offsets_even[step_idx];
      size_t offset_odd = step_offsets_odd[step_idx];

      const BF16* v_ptr = v_tile_b_curr + v_offset;
      const BF16* v_ptr_next = v_tile_b_curr + v_next_offset;

      VBF B_even0, B_even1, B_even2, B_even3;
      VBF B_odd0, B_odd1, B_odd2, B_odd3;

      B_even0 = hn::LoadU(dbf, v_ptr + offset_even);
      B_odd0 = hn::LoadU(dbf, v_ptr + offset_odd);
      B_even1 = hn::LoadU(dbf, v_ptr + offset_even + 32);
      B_odd1 = hn::LoadU(dbf, v_ptr + offset_odd + 32);

      B_even2 = hn::LoadU(dbf, v_ptr_next + offset_even);
      B_odd2 = hn::LoadU(dbf, v_ptr_next + offset_odd);
      B_even3 = hn::LoadU(dbf, v_ptr_next + offset_even + 32);
      B_odd3 = hn::LoadU(dbf, v_ptr_next + offset_odd + 32);

      // Even halves first (A0, A2, A4, A6)
      auto load_A_even = [&](size_t idx) HWY_ATTR {
        return hn::LoadU(dbf, q_ptr + 2 * idx * kBf16Lanes);
      };
      Accumulate4x4Grid<kNumQueries>(
          df, load_A_even, B_even0, B_even1, B_even2, B_even3, C00, C01, C02,
          C03, C10, C11, C12, C13, C20, C21, C22, C23, C30, C31, C32, C33);

      // Odd halves second (A1, A3, A5, A7)
      auto load_A_odd = [&](size_t idx) HWY_ATTR {
        return hn::LoadU(dbf, q_ptr + (2 * idx + 1) * kBf16Lanes);
      };
      Accumulate4x4Grid<kNumQueries>(
          df, load_A_odd, B_odd0, B_odd1, B_odd2, B_odd3, C00, C01, C02, C03,
          C10, C11, C12, C13, C20, C21, C22, C23, C30, C31, C32, C33);
    }

    // Reduce accumulators to 128-bit and add scaled old values
    auto reduce_and_store_pair = [&](size_t r, size_t col_g, VF acc0,
                                     VF acc1) HWY_ATTR {
      acc0 = SumReduceSegments(df, acc0);
      acc1 = SumReduceSegments(df, acc1);

      // Safe extraction of the lowest 128-bits (4 lanes) via aligned stack
      // spill/load to ensure cross-compilation safety on x86/AVX targets.
      HWY_ALIGN float temp0[hn::MaxLanes(df)];
      HWY_ALIGN float temp1[hn::MaxLanes(df)];
      hn::StoreU(acc0, df, temp0);
      hn::StoreU(acc1, df, temp1);
      VF4 acc0_red = hn::LoadU(df4, temp0);
      VF4 acc1_red = hn::LoadU(df4, temp1);

      // Load and scale old values (128-bit)
      float scale0 = scales_old[2 * r];
      float scale1 = (2 * r + 1 < kNumQueries) ? scales_old[2 * r + 1] : 1.0f;
      VF4 s0 = hn::Set(df4, scale0);
      VF4 s1 = hn::Set(df4, scale1);

      const float* row0 = att_out + (q_base_idx + 2 * r) * att_out_stride +
                          ch_base + col_g * 4;
      VF4 old0 = hn::Mul(hn::LoadU(df4, row0), s0);

      VF4 old1;
      if (2 * r + 1 < kNumQueries) {
        const float* row1 = att_out +
                            (q_base_idx + 2 * r + 1) * att_out_stride +
                            ch_base + col_g * 4;
        old1 = hn::Mul(hn::LoadU(df4, row1), s1);
      } else {
        old1 = hn::Zero(df4);
      }

      // Interleave old values to match accumulator layout
      VF4 old_acc0 = hn::ConcatLowerLower(df4, old1, old0);
      VF4 old_acc1 = hn::ConcatUpperUpper(df4, old1, old0);

      // Add to reduced accumulators
      VF4 final_acc0 = hn::Add(acc0_red, old_acc0);
      VF4 final_acc1 = hn::Add(acc1_red, old_acc1);

      // Undo interleaving and store back
      float* out = att_out + (q_base_idx + 2 * r) * att_out_stride + ch_base +
                   col_g * 4;
      VF4 q0 = ConcatLowerLower_VLA(df4, final_acc1, final_acc0);
      hn::StoreU(q0, df4, out);

      if (2 * r + 1 < kNumQueries) {
        float* out1 = att_out + (q_base_idx + 2 * r + 1) * att_out_stride +
                      ch_base + col_g * 4;
        const VF4 q1 = ConcatUpperUpper_VLA(df4, final_acc1, final_acc0);
        hn::StoreU(q1, df4, out1);
      }
    };

    if constexpr (kNumQueries >= 1) {
      reduce_and_store_pair(0, 0, C00, C01);
      reduce_and_store_pair(0, 1, C02, C03);
    }
    if constexpr (kNumQueries >= 3) {
      reduce_and_store_pair(1, 0, C10, C11);
      reduce_and_store_pair(1, 1, C12, C13);
    }
    if constexpr (kNumQueries >= 5) {
      reduce_and_store_pair(2, 0, C20, C21);
      reduce_and_store_pair(2, 1, C22, C23);
    }
    if constexpr (kNumQueries >= 7) {
      reduce_and_store_pair(3, 0, C30, C31);
      reduce_and_store_pair(3, 1, C32, C33);
    }
  }
}

template <int kNumQueries, size_t kRegBytes,
          typename DF_T = hn::CappedTag<float, kRegBytes / sizeof(float)>,
          typename DBF_T = hn::Repartition<hwy::bfloat16_t, DF_T>,
          typename KV_T>
HWY_INLINE void TileFlashAttentionSVBlock(
    size_t q_base_idx, const KV_T* const* HWY_RESTRICT block_tiles,
    size_t actual_steps, size_t qkv_dim, const float* HWY_RESTRICT scales_old,
    const float* HWY_RESTRICT q_scales_new,
    const float* HWY_RESTRICT softmax_buf, float* HWY_RESTRICT att_out,
    size_t att_out_stride, const GroupInfo* group_infos = nullptr,
    size_t num_groups = 0, const uint8_t* HWY_RESTRICT q_weights_pre = nullptr,
    const float* HWY_RESTRICT w_scales_pre = nullptr) {
  if constexpr (IsInt8<KV_T>()) {
    TileFlashAttentionSVBlockInt8<kNumQueries>(
        q_base_idx, qkv_dim, scales_old, att_out, att_out_stride, group_infos,
        num_groups, q_weights_pre, w_scales_pre);
  } else {
    TileFlashAttentionSVBlockBF16<kNumQueries, kRegBytes, DF_T, DBF_T, KV_T>(
        q_base_idx, block_tiles, actual_steps, qkv_dim, scales_old,
        q_scales_new, softmax_buf, att_out, att_out_stride);
  }
}

template <class DF, class VF = hn::Vec<DF>>
HWY_INLINE float FindBlockMaxSingleQuery(DF df,
                                         const float* HWY_RESTRICT q_logits,
                                         size_t actual_block_size) {
  float block_max = kMaskedLogitVal;
  VF v_max0 = hn::Set(df, block_max);
  VF v_max1 = v_max0;
  VF v_max2 = v_max0;
  VF v_max3 = v_max0;

  size_t t = 0;
  const size_t L_f = hn::Lanes(df);
  const size_t unroll_step = 4 * L_f;
  for (; t + unroll_step <= actual_block_size; t += unroll_step) {
    v_max0 = hn::Max(v_max0, hn::LoadU(df, q_logits + t));
    v_max1 = hn::Max(v_max1, hn::LoadU(df, q_logits + t + L_f));
    v_max2 = hn::Max(v_max2, hn::LoadU(df, q_logits + t + 2 * L_f));
    v_max3 = hn::Max(v_max3, hn::LoadU(df, q_logits + t + 3 * L_f));
  }
  for (; t + L_f <= actual_block_size; t += L_f) {
    v_max0 = hn::Max(v_max0, hn::LoadU(df, q_logits + t));
  }
  v_max0 = hn::Max(hn::Max(v_max0, v_max1), hn::Max(v_max2, v_max3));
  if (t < actual_block_size) {
    const size_t remaining = actual_block_size - t;
    VF v_logits = hn::LoadN(df, q_logits + t, remaining);
    auto mask = hn::FirstN(df, remaining);
    VF masked_logits =
        hn::IfThenElse(mask, v_logits, hn::Set(df, kMaskedLogitVal));
    v_max0 = hn::Max(v_max0, masked_logits);
  }
  return std::max(block_max, hn::ReduceMax(df, v_max0));
}

// Adds a block to the running softmax of one query. `new_m` is the maximum
// logit so far, including this block, and `block_sum` the sum of
// exp(logit - new_m) over this block. Sets `scale_old`, the factor for the
// att_out of the previous blocks, and returns the factor for the weights of
// this block.
HWY_INLINE float UpdateSoftmaxState(float new_m, float block_sum,
                                    float& max_logit,
                                    float& exp_denominator_sum,
                                    float& scale_old) {
  const float old_m = max_logit;
  const float old_sum = exp_denominator_sum;
  float exp_diff = 1.0f;
  if (old_m != new_m) {
    using D1 = hn::CappedTag<float, 1>;
    const D1 d1;
    using VF1 = hn::Vec<D1>;
    const VF1 v_diff = hn::Set(d1, old_m - new_m);
    const VF1 v_exp = hn::FastExpMinusOrZero(d1, v_diff);
    exp_diff = hn::GetLane(v_exp);
  }
  const float new_sum = old_sum * exp_diff + block_sum;

  scale_old = (new_sum > 0.0f) ? (old_sum * exp_diff) / new_sum : 1.0f;
  max_logit = new_m;
  exp_denominator_sum = new_sum;
  return (new_sum > 0.0f) ? (1.0f / new_sum) : 0.0f;
}

template <class DF, class VF = hn::Vec<DF>>
HWY_INLINE void UpdateOnlineSoftmaxSingleQuery(
    DF df, float* HWY_RESTRICT q_logits, size_t actual_block_size,
    size_t q,         // global query index
    float block_max,  // maximum of `q_logits`
    float* HWY_RESTRICT max_logits, float* HWY_RESTRICT exp_denominator_sums,
    size_t q_offset,  // local query index in the group (0..7)
    float* HWY_RESTRICT scales_old, float* HWY_RESTRICT q_scales_new) {
  float new_m = std::max(max_logits[q], block_max);

  float block_sum = 0.0f;
  VF v_sum0 = hn::Zero(df);
  VF v_sum1 = hn::Zero(df);
  VF v_sum2 = hn::Zero(df);
  VF v_sum3 = hn::Zero(df);
  VF v_new_m = hn::Set(df, new_m);

  size_t t = 0;
  const size_t L_f = hn::Lanes(df);
  const size_t unroll_step = 4 * L_f;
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
    v_sum0 = hn::Add(v_sum0, hn::IfThenElseZero(mask, v_exp));
  }
  block_sum = hn::ReduceSum(df, v_sum0);

  q_scales_new[q_offset] =
      UpdateSoftmaxState(new_m, block_sum, max_logits[q],
                         exp_denominator_sums[q], scales_old[q_offset]);
}

// Number of quantized packets per group of 8 tokens in the int8 path.
constexpr size_t kNumQuantizedPackets = 4;
// Number of weight scales the int8 path quantizes against.
constexpr size_t kNumWeightScales = 8;

// The int8 kernels below are alternatives to the ones above, selected by
// `ArmInt8FlashAttentionOpts`. They are bit-exact with them, except for
// `UpdateOnlineSoftmaxSinglePassInt8Opt`.

// Truncates four vectors with lanes in [0, 256) to u8, preserving their order.
HWY_INLINE hn::Vec<hn::Full128<uint8_t>> Pack4FloatToU8x16(
    hn::Vec<hn::Full128<float>> f0, hn::Vec<hn::Full128<float>> f1,
    hn::Vec<hn::Full128<float>> f2, hn::Vec<hn::Full128<float>> f3) {
  const hn::Full128<uint32_t> du32;
  const hn::Full128<uint16_t> du16;
  const hn::Full128<uint8_t> du8;
  // Cheaper than `OrderedDemote2To` on SVE2 because no saturation is required.
  return hn::OrderedTruncate2To(
      du8,
      hn::OrderedTruncate2To(du16, hn::ConvertTo(du32, f0),
                             hn::ConvertTo(du32, f1)),
      hn::OrderedTruncate2To(du16, hn::ConvertTo(du32, f2),
                             hn::ConvertTo(du32, f3)));
}

// Returns whether a query with inclusive range `[start, last]` has at least one
// unmasked token in the block `[position, position + actual_block_size)`.
HWY_INLINE bool IsQueryActiveInBlock(size_t start, size_t last, size_t position,
                                     size_t actual_block_size) {
  return start <= last && position + actual_block_size > start &&
         position <= last;
}

// Loads the V scales of a block (for `num_groups` 8-token groups, writing
// `num_groups * 8` floats to `v_scales` and `ln_v_scales`) and computes their
// logarithms. Scales that are not finite and positive (zero, negative, +inf, or
// NaN) are replaced with 0 and `kMaskedLogitVal`: non-positive values are
// outside `FastLog`'s domain, +inf causes `0 * inf = NaN` on masked tokens, and
// NaN weights would otherwise pack to 255.
HWY_INLINE void PrepromoteBlockVScalesInt8Opt(
    const GroupInfo* HWY_RESTRICT group_infos, size_t num_groups,
    float* HWY_RESTRICT v_scales, float* HWY_RESTRICT ln_v_scales) {
  using BF16 = hwy::bfloat16_t;
  using DF4 = hn::Full128<float>;
  const DF4 df4;
  using VF4 = hn::Vec<DF4>;
  using DBF8 = hn::Full128<BF16>;
  const DBF8 dbf8;
  constexpr size_t kTileSize = KVCache::kTileSize;
  constexpr size_t kGroupsPerTile = kTileSize / 8;
  static_assert(kGroupsPerTile == 4);

  auto store = [&](VF4 scale, size_t token) HWY_ATTR {
    const hn::Mask<DF4> is_positive =
        hn::And(hn::Gt(scale, hn::Zero(df4)), hn::IsFinite(scale));
    hn::StoreU(hn::IfThenElseZero(is_positive, scale), df4, v_scales + token);
    hn::StoreU(
        hn::IfThenElse(is_positive,
                       hn::FastLog</*kHandleSubnormals=*/true>(df4, scale),
                       hn::Set(df4, kMaskedLogitVal)),
        df4, ln_v_scales + token);
  };
  for (size_t g = 0; g < num_groups; ++g) {
    const auto& gi = group_infos[g];
    HWY_DASSERT(gi.token_in_tile % 8 == 0 && gi.token_in_tile < kTileSize);
    const hn::Vec<DBF8> scales =
        LoadUnalignedBF16(dbf8, gi.v_scales + gi.token_in_tile * sizeof(BF16));
    store(hn::PromoteLowerTo(df4, scales), g * 8);
    store(hn::PromoteUpperTo(df4, scales), g * 8 + 4);
  }
}

// Replaces `UpdateOnlineSoftmaxSingleQuery` and `QuantizeAndPackSoftmaxProbs`
// for up to 8 queries using fixed 128-bit (`Full128`) vectors (targeting
// 128-bit Arm NEON/SVE2). The latter must know the largest weight before it can
// quantize, hence it stores and reloads all weights. This computes the maximum
// unnormalized scaled weight `u = exp(logit - m) * v_scale` from shifted logits
// instead:
//   u_max = max(exp(logit - m) * v_scale)
//         = exp(max((logit - m) + ln(v_scale))).
//
// `v_scales` and `ln_v_scales` each hold `actual_block_size` floats prepared by
// `PrepromoteBlockVScalesInt8Opt`. `block_max` holds precomputed per-query
// block maxima when available, or is nullptr to scan them here. `scales_old`
// must be initialized to 1, which remains for inactive queries. Inactive query
// pairs leave `q_weights_buf` untouched (callers whose SV kernel reads
// `q_weights_buf` unconditionally must pre-zero it; `w_scales_buf` is set to
// 0). Out-of-line (`HWY_NOINLINE`) to keep the driver stack frame small and
// avoid register-pressure interference.
inline HWY_NOINLINE void UpdateOnlineSoftmaxSinglePassInt8Opt(
    size_t q_base_idx, size_t actual_q_count, size_t position,
    size_t actual_block_size, hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query,
    const float* HWY_RESTRICT softmax_buf, const float* HWY_RESTRICT block_max,
    const float* HWY_RESTRICT v_scales, const float* HWY_RESTRICT ln_v_scales,
    float* HWY_RESTRICT max_logits, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT scales_old, uint8_t* HWY_RESTRICT q_weights_buf,
    float* HWY_RESTRICT w_scales_buf) {
  HWY_DASSERT(actual_block_size % 8 == 0);
  HWY_DASSERT(actual_block_size <= kArmBlockSizeInt8);
  HWY_DASSERT(actual_q_count <= kNumWeightScales);
  using DF4 = hn::Full128<float>;
  const DF4 df4;
  using VF4 = hn::Vec<DF4>;
  const hn::Full128<uint8_t> du8;
  const hn::CappedTag<float, 1> d1;

  // Exclude tokens where `FastExpMinusOrZero(df4, l - m)` flushes to 0.0f;
  // otherwise a flushed token with a huge V scale (e.g. l - m = -90,
  // v_scale = 2^120) would dominate `u_max` and zero out surviving tokens.
  // `FastExpMinusOrZero` flushes when round(x * log2(e)) <= -127, transitioning
  // at `kExpZeroCutoffFma` (FMA / older Highway `fast_math`) or
  // `kExpZeroCutoffNoFma` (non-FMA / associative math). Probed once per block
  // through a volatile input on `df4` so the probe uses the same runtime
  // contraction as the main loop (avoiding compile-time constant-folding
  // divergence under `-ffp-contract=fast` on `HWY_EMU128`). Assumes standard
  // non-FTZ/non-DAZ floating-point mode (`FPCR.FZ` / `MXCSR.FTZ` off); under
  // FTZ, subnormal outputs in (-87.683, -87.337) would flush to 0 despite
  // passing the cutoff.
  constexpr float kExpZeroCutoffFma = -87.6831207f;
  constexpr float kExpZeroCutoffNoFma = -87.6831284f;
  const volatile float probe_x = kExpZeroCutoffFma;
  const float exp_zero_cutoff =
      hn::GetLane(hn::FastExpMinusOrZero(df4, hn::Set(df4, probe_x))) == 0.0f
          ? kExpZeroCutoffFma
          : kExpZeroCutoffNoFma;
  const VF4 v_exp_cutoff = hn::Set(df4, exp_zero_cutoff);
  const VF4 v_masked = hn::Set(df4, kMaskedLogitVal);

  auto is_in_range = [&](size_t q) {
    if (q >= actual_q_count) return false;
    return IsQueryActiveInBlock(start_pos_per_query[q_base_idx + q],
                                last_pos_per_query[q_base_idx + q], position,
                                actual_block_size);
  };
  auto get_bm = [&](size_t q) HWY_ATTR {
    const size_t r = q_base_idx + q;
    return block_max != nullptr ? block_max[r]
                                : FindBlockMaxSingleQuery(
                                      df4, softmax_buf + r * kArmBlockSizeInt8,
                                      actual_block_size);
  };

  constexpr size_t kPackedBytesPerPair = 16;
  constexpr size_t kPackedBytesPerGroup =
      kNumQuantizedPackets * kPackedBytesPerPair;
  static_assert(kPackedBytesPerGroup == 64);

  for (size_t q0 = 0; q0 < kNumWeightScales; q0 += 2) {
    const size_t q1 = q0 + 1;
    // Require `bm > kMaskedLogitVal` (also rejecting NaN): if all unmasked
    // logits are NaN, -inf, or <= kMaskedLogitVal while `max_logits` starts
    // below `kMaskedLogitVal`, clamping `m` to `kMaskedLogitVal` would give
    // masked sentinel lanes `logit - m == 0` and leak masked V tokens.
    const float bm0 = is_in_range(q0) ? get_bm(q0) : kMaskedLogitVal;
    const float bm1 = is_in_range(q1) ? get_bm(q1) : kMaskedLogitVal;
    const bool active0 = bm0 > kMaskedLogitVal;
    const bool active1 = bm1 > kMaskedLogitVal;
    // The SV kernel multiplies by this, hence ignores the weights of inactive
    // queries.
    w_scales_buf[q0] = 0.0f;
    w_scales_buf[q1] = 0.0f;
    if (!active0 && !active1) continue;
    // If only one query is active, compute it twice and discard the copy.
    // `logits0` and `logits1` intentionally alias in that case.
    const size_t row0 = q_base_idx + (active0 ? q0 : q1);
    const size_t row1 = q_base_idx + (active1 ? q1 : q0);
    const float* logits0 = softmax_buf + row0 * kArmBlockSizeInt8;
    const float* logits1 = softmax_buf + row1 * kArmBlockSizeInt8;

    const float m0 = std::max(max_logits[row0], active0 ? bm0 : bm1);
    const float m1 = (row1 == row0) ? m0 : std::max(max_logits[row1], bm1);
    const VF4 v_m0 = hn::Set(df4, m0);
    const VF4 v_m1 = hn::Set(df4, m1);

    VF4 ln_u0_lo = v_masked, ln_u0_hi = v_masked;
    VF4 ln_u1_lo = v_masked, ln_u1_hi = v_masked;
    for (size_t t = 0; t < actual_block_size; t += 8) {
      const VF4 ln_lo = hn::LoadU(df4, ln_v_scales + t);
      const VF4 ln_hi = hn::LoadU(df4, ln_v_scales + t + 4);
      const VF4 diff0_lo = hn::Sub(hn::LoadU(df4, logits0 + t), v_m0);
      const VF4 diff0_hi = hn::Sub(hn::LoadU(df4, logits0 + t + 4), v_m0);
      const VF4 diff1_lo = hn::Sub(hn::LoadU(df4, logits1 + t), v_m1);
      const VF4 diff1_hi = hn::Sub(hn::LoadU(df4, logits1 + t + 4), v_m1);
      ln_u0_lo = hn::MaskedMaxOr(ln_u0_lo, hn::Gt(diff0_lo, v_exp_cutoff),
                                 ln_u0_lo, hn::Add(diff0_lo, ln_lo));
      ln_u0_hi = hn::MaskedMaxOr(ln_u0_hi, hn::Gt(diff0_hi, v_exp_cutoff),
                                 ln_u0_hi, hn::Add(diff0_hi, ln_hi));
      ln_u1_lo = hn::MaskedMaxOr(ln_u1_lo, hn::Gt(diff1_lo, v_exp_cutoff),
                                 ln_u1_lo, hn::Add(diff1_lo, ln_lo));
      ln_u1_hi = hn::MaskedMaxOr(ln_u1_hi, hn::Gt(diff1_hi, v_exp_cutoff),
                                 ln_u1_hi, hn::Add(diff1_hi, ln_hi));
    }
    const float ln_u_max0 = hn::ReduceMax(df4, hn::Max(ln_u0_lo, ln_u0_hi));
    const float ln_u_max1 = hn::ReduceMax(df4, hn::Max(ln_u1_lo, ln_u1_hi));

    // `FastExp<true>` is required (the `<false>` variant overflows near max
    // BF16). Because l <= m for all finite logits and max finite BF16 v_scale
    // is ~3.39e38, ln_u_max <= ln(3.39e38) ~= 88.719 (above Highway's
    // documented +88 hint, but strictly below ln(FLT_MAX) ~= 88.7228, keeping
    // `FastExp<true>` finite without wrap-around).
    const float u_max0 = hn::GetLane(
        hn::FastExp</*kHandleSubnormals=*/true>(d1, hn::Set(d1, ln_u_max0)));
    const float u_max1 = hn::GetLane(
        hn::FastExp</*kHandleSubnormals=*/true>(d1, hn::Set(d1, ln_u_max1)));

    // Threshold applies to unnormalized `u_max` here (whereas baseline checks
    // normalized `u_max / new_sum > kMinScaledWeightCutoff`).
    const bool valid_u_max0 =
        std::isfinite(u_max0) && u_max0 > kMinScaledWeightCutoff;
    const bool valid_u_max1 =
        std::isfinite(u_max1) && u_max1 > kMinScaledWeightCutoff;
    const VF4 inv_u0 = hn::Set(df4, valid_u_max0 ? 255.0f / u_max0 : 0.0f);
    const VF4 inv_u1 = hn::Set(df4, valid_u_max1 ? 255.0f / u_max1 : 0.0f);

    auto quantize = [&](VF4 e, VF4 v_scale, VF4 inv_u) HWY_ATTR {
      // Multiply by v_scale first: v_scale * inv_u could overflow to infinity,
      // which results in NaN if `e` is 0. Use `+ 0.5f` + `Min(255.0f)` +
      // unsigned truncation instead of `NearestInt` to avoid `Round` +
      // `ConvertTo` on SVE2 while keeping lanes in [0, 256) for
      // `Pack4FloatToU8x16`.
      const VF4 u = hn::Mul(e, v_scale);
      return hn::Min(hn::MulAdd(u, inv_u, hn::Set(df4, 0.5f)),
                     hn::Set(df4, 255.0f));
    };

    VF4 sum0 = hn::Zero(df4), sum1 = hn::Zero(df4);
    // Packed layout is [group (8 tokens)][query_pair (0..3)][16 bytes].
    uint8_t* HWY_RESTRICT packed =
        q_weights_buf + (q0 / 2) * kPackedBytesPerPair;
    for (size_t t = 0; t < actual_block_size; t += 8) {
      const VF4 diff0_lo = hn::Sub(hn::LoadU(df4, logits0 + t), v_m0);
      const VF4 diff0_hi = hn::Sub(hn::LoadU(df4, logits0 + t + 4), v_m0);
      const VF4 diff1_lo = hn::Sub(hn::LoadU(df4, logits1 + t), v_m1);
      const VF4 diff1_hi = hn::Sub(hn::LoadU(df4, logits1 + t + 4), v_m1);
      const VF4 e0_lo = hn::FastExpMinusOrZero(df4, diff0_lo);
      const VF4 e0_hi = hn::FastExpMinusOrZero(df4, diff0_hi);
      const VF4 e1_lo = hn::FastExpMinusOrZero(df4, diff1_lo);
      const VF4 e1_hi = hn::FastExpMinusOrZero(df4, diff1_hi);
      sum0 = hn::Add(sum0, hn::Add(e0_lo, e0_hi));
      sum1 = hn::Add(sum1, hn::Add(e1_lo, e1_hi));
      const VF4 vs_lo = hn::LoadU(df4, v_scales + t);
      const VF4 vs_hi = hn::LoadU(df4, v_scales + t + 4);
      hn::StoreU(Pack4FloatToU8x16(quantize(e0_lo, vs_lo, inv_u0),
                                   quantize(e0_hi, vs_hi, inv_u0),
                                   quantize(e1_lo, vs_lo, inv_u1),
                                   quantize(e1_hi, vs_hi, inv_u1)),
                 du8, packed + (t / 8) * kPackedBytesPerGroup);
    }

    auto finish = [&](size_t q, float m, VF4 sum, float u_max,
                      bool valid_u_max) HWY_ATTR {
      const float q_scale = UpdateSoftmaxState(
          m, hn::ReduceSum(df4, sum), max_logits[q_base_idx + q],
          exp_denominator_sums[q_base_idx + q], scales_old[q]);
      w_scales_buf[q] = valid_u_max ? (u_max * q_scale / 255.0f) : 0.0f;
    };
    if (active0) {
      finish(q0, m0, sum0, u_max0, valid_u_max0);
    }
    if (active1) {
      finish(q1, m1, sum1, u_max1, valid_u_max1);
    }
  }
}

// Computes the logits of `kNumQueries` queries for one 32-token K tile
// starting at `tile_pos` (a multiple of `KVCache::kTileSize`), processing
// `sub_count` sub-tiles of `kBf16Lanes` tokens, and raises `block_max` to their
// per-query maximum. Caller must pre-fill `softmax_buf` with `kMaskedLogitVal`
// because fully-masked sub-tiles are skipped. `kHasSoftCap` is a template
// argument because calls to tanh in the loop force register spills, even if
// they are skipped at runtime.
template <size_t kNumQueries, size_t kRegBytes, bool kHasSoftCap>
HWY_INLINE void QKTile32QueryGroupInt8Opt(
    size_t tile_pos, size_t sub_count, size_t qkv_dim,
    const int8_t* HWY_RESTRICT q_group, const float* HWY_RESTRICT q_scales,
    const int8_t* HWY_RESTRICT tile_base, float att_cap, float one_over_cap,
    size_t min_start, size_t max_start, size_t min_last, size_t max_last,
    const size_t* HWY_RESTRICT start_pos, const size_t* HWY_RESTRICT last_pos,
    float* HWY_RESTRICT softmax_buf, float* HWY_RESTRICT block_max) {
  static_assert(kNumQueries >= 1 && kNumQueries <= 8);
  static_assert(kRegBytes == 16 || kRegBytes == 32 || kRegBytes == 64);
  using BF16 = hwy::bfloat16_t;
  using DF = hn::CappedTag<float, kRegBytes / sizeof(float)>;
  using DBF = hn::Repartition<BF16, DF>;
  using DU = hn::Repartition<uint32_t, DF>;
  using DI32 = hn::Repartition<int32_t, DF>;
  using DI8 = hn::Repartition<int8_t, DF>;
  const DF df;
  const DBF dbf;
  const DU du;
  const DI32 di32;
  const DI8 di8;
  using VF = hn::Vec<DF>;
  using VI32 = hn::Vec<DI32>;
  using VI8 = hn::Vec<DI8>;
  using VBF = hn::Vec<DBF>;

  constexpr size_t kBf16Lanes = kRegBytes / sizeof(BF16);
  constexpr size_t kTileSize = KVCache::kTileSize;
  constexpr size_t kBlockSize = kArmBlockSizeInt8;
  constexpr size_t kChannelsPerGroup = 8;
  constexpr size_t kKGroupBytes = kChannelsPerGroup * kTileSize;

  HWY_DASSERT(tile_pos % kTileSize == 0);
  // KV tiles may be only byte-aligned.
  const int8_t* HWY_RESTRICT k_scales = tile_base + 2 * qkv_dim * kTileSize;

  const VF v_masked = hn::Set(df, kMaskedLogitVal);
  VF max0 = v_masked, max1 = v_masked, max2 = v_masked, max3 = v_masked;
  VF max4 = v_masked, max5 = v_masked, max6 = v_masked, max7 = v_masked;

  for (size_t sub = 0; sub < sub_count; ++sub) {
    const size_t current_pos = tile_pos + sub * kBf16Lanes;
    // The caller filled `softmax_buf` with kMaskedLogitVal.
    if (current_pos + kBf16Lanes <= min_start || current_pos > max_last) {
      continue;
    }

    VI32 acc00 = hn::Zero(di32), acc01 = hn::Zero(di32), acc02 = hn::Zero(di32),
         acc03 = hn::Zero(di32);
    VI32 acc10 = hn::Zero(di32), acc11 = hn::Zero(di32), acc12 = hn::Zero(di32),
         acc13 = hn::Zero(di32);
    VI32 acc20 = hn::Zero(di32), acc21 = hn::Zero(di32), acc22 = hn::Zero(di32),
         acc23 = hn::Zero(di32);
    VI32 acc30 = hn::Zero(di32), acc31 = hn::Zero(di32), acc32 = hn::Zero(di32),
         acc33 = hn::Zero(di32);

    const int8_t* HWY_RESTRICT k_ptr =
        tile_base + sub * (kBf16Lanes * kChannelsPerGroup);
    for (size_t ch_base = 0; ch_base < qkv_dim; ch_base += kChannelsPerGroup) {
      const VI8 B0 = hn::LoadU(di8, k_ptr + 0 * kRegBytes);
      const VI8 B1 = hn::LoadU(di8, k_ptr + 1 * kRegBytes);
      const VI8 B2 = hn::LoadU(di8, k_ptr + 2 * kRegBytes);
      const VI8 B3 = hn::LoadU(di8, k_ptr + 3 * kRegBytes);
      k_ptr += kKGroupBytes;

      auto load_A = [&](size_t idx) HWY_ATTR {
        return LoadAndDuplicateQueries<kRegBytes>(
            di8, q_group + idx * 2 * qkv_dim + ch_base * 2);
      };
      Accumulate4x4Grid<static_cast<int>(kNumQueries)>(
          di32, load_A, B0, B1, B2, B3, acc00, acc01, acc02, acc03, acc10,
          acc11, acc12, acc13, acc20, acc21, acc22, acc23, acc30, acc31, acc32,
          acc33);
    }

    const VBF k_scales_bf16 =
        LoadUnalignedBF16(dbf, k_scales + sub * kBf16Lanes * sizeof(BF16));
    const VF k_scales_lo = hn::PromoteLowerTo(df, k_scales_bf16);
    const VF k_scales_hi = hn::PromoteUpperTo(df, k_scales_bf16);

    // Each 128-bit block of an accumulator holds two tokens of the even query,
    // then the same two tokens of the odd query. ConcatLowerLower_VLA collects
    // even-query tokens across blocks into `even_lo` / `even_hi` in token order
    // (lower half / upper half of `sub`); ConcatUpperUpper_VLA does the same
    // for the odd query into `odd_lo` / `odd_hi`.
    auto unpack_and_scale = [&](size_t pair, VI32 acc0, VI32 acc1, VI32 acc2,
                                VI32 acc3, VF& even_lo, VF& even_hi, VF& odd_lo,
                                VF& odd_hi) HWY_ATTR {
      const VF q_scale_even = hn::Set(df, q_scales[2 * pair]);
      const VF q_scale_odd = (2 * pair + 1 < kNumQueries)
                                 ? hn::Set(df, q_scales[2 * pair + 1])
                                 : hn::Zero(df);
      const VF c0 = hn::ConvertTo(df, acc0);
      const VF c1 = hn::ConvertTo(df, acc1);
      const VF c2 = hn::ConvertTo(df, acc2);
      const VF c3 = hn::ConvertTo(df, acc3);
      even_lo = hn::Mul(ConcatLowerLower_VLA(df, c1, c0),
                        hn::Mul(q_scale_even, k_scales_lo));
      odd_lo = hn::Mul(ConcatUpperUpper_VLA(df, c1, c0),
                       hn::Mul(q_scale_odd, k_scales_lo));
      even_hi = hn::Mul(ConcatLowerLower_VLA(df, c3, c2),
                        hn::Mul(q_scale_even, k_scales_hi));
      odd_hi = hn::Mul(ConcatUpperUpper_VLA(df, c3, c2),
                       hn::Mul(q_scale_odd, k_scales_hi));
    };

    VF x0_0 = hn::Zero(df), x0_1 = hn::Zero(df), x1_0 = hn::Zero(df),
       x1_1 = hn::Zero(df);
    VF x2_0 = hn::Zero(df), x2_1 = hn::Zero(df), x3_0 = hn::Zero(df),
       x3_1 = hn::Zero(df);
    VF x4_0 = hn::Zero(df), x4_1 = hn::Zero(df), x5_0 = hn::Zero(df),
       x5_1 = hn::Zero(df);
    VF x6_0 = hn::Zero(df), x6_1 = hn::Zero(df), x7_0 = hn::Zero(df),
       x7_1 = hn::Zero(df);

    if constexpr (kNumQueries >= 1) {
      unpack_and_scale(0, acc00, acc01, acc02, acc03, x0_0, x0_1, x1_0, x1_1);
    }
    if constexpr (kNumQueries >= 3) {
      unpack_and_scale(1, acc10, acc11, acc12, acc13, x2_0, x2_1, x3_0, x3_1);
    }
    if constexpr (kNumQueries >= 5) {
      unpack_and_scale(2, acc20, acc21, acc22, acc23, x4_0, x4_1, x5_0, x5_1);
    }
    if constexpr (kNumQueries >= 7) {
      unpack_and_scale(3, acc30, acc31, acc32, acc33, x6_0, x6_1, x7_0, x7_1);
    }

    if constexpr (kHasSoftCap) {
      constexpr size_t kFirstHalf = std::min(kNumQueries, size_t{4});
      constexpr size_t kSecondHalf = kNumQueries - kFirstHalf;
      ApplySoftCap<static_cast<int>(kFirstHalf * 2)>(df, att_cap, one_over_cap,
                                                     x0_0, x0_1, x1_0, x1_1,
                                                     x2_0, x2_1, x3_0, x3_1);
      if constexpr (kNumQueries > 4) {
        ApplySoftCap<static_cast<int>(kSecondHalf * 2)>(
            df, att_cap, one_over_cap, x4_0, x4_1, x5_0, x5_1, x6_0, x6_1, x7_0,
            x7_1);
      }
    }

    if (current_pos < max_start || current_pos + kBf16Lanes - 1 > min_last) {
      ApplyMasking<static_cast<int>(kNumQueries)>(
          df, du, current_pos, start_pos, last_pos, x0_0, x0_1, x1_0, x1_1,
          x2_0, x2_1, x3_0, x3_1, x4_0, x4_1, x5_0, x5_1, x6_0, x6_1, x7_0,
          x7_1);
    }

    auto store_and_max = [&](size_t q, VF lo, VF hi, VF& max) HWY_ATTR {
      float* HWY_RESTRICT dst = softmax_buf + q * kBlockSize + sub * kBf16Lanes;
      hn::StoreU(lo, df, dst);
      hn::StoreU(hi, df, dst + hn::Lanes(df));
      max = hn::Max(max, hn::Max(lo, hi));
    };
    if constexpr (kNumQueries >= 1) store_and_max(0, x0_0, x0_1, max0);
    if constexpr (kNumQueries >= 2) store_and_max(1, x1_0, x1_1, max1);
    if constexpr (kNumQueries >= 3) store_and_max(2, x2_0, x2_1, max2);
    if constexpr (kNumQueries >= 4) store_and_max(3, x3_0, x3_1, max3);
    if constexpr (kNumQueries >= 5) store_and_max(4, x4_0, x4_1, max4);
    if constexpr (kNumQueries >= 6) store_and_max(5, x5_0, x5_1, max5);
    if constexpr (kNumQueries >= 7) store_and_max(6, x6_0, x6_1, max6);
    if constexpr (kNumQueries >= 8) store_and_max(7, x7_0, x7_1, max7);
  }

  auto update_block_max = [&](size_t q, VF max) HWY_ATTR {
    block_max[q] = std::max(block_max[q], hn::ReduceMax(df, max));
  };
  if constexpr (kNumQueries >= 1) update_block_max(0, max0);
  if constexpr (kNumQueries >= 2) update_block_max(1, max1);
  if constexpr (kNumQueries >= 3) update_block_max(2, max2);
  if constexpr (kNumQueries >= 4) update_block_max(3, max3);
  if constexpr (kNumQueries >= 5) update_block_max(4, max4);
  if constexpr (kNumQueries >= 6) update_block_max(5, max5);
  if constexpr (kNumQueries >= 7) update_block_max(6, max6);
  if constexpr (kNumQueries >= 8) update_block_max(7, max7);
}

// Computes the logits of all queries for one block, one 32-token tile at a
// time. Caller must pre-fill `softmax_buf` with `kMaskedLogitVal`; `block_max`
// is initialized and receives the maximum logit of each query. Out-of-line
// (`HWY_NOINLINE`) to keep the driver stack frame small and avoid register
// pressure interfering with the baseline path.
template <size_t kRegBytes, bool kHasSoftCap>
HWY_NOINLINE void QKBlockInt8Tile32Opt(
    size_t q_count, size_t qkv_dim, size_t position, size_t actual_steps,
    const int8_t* HWY_RESTRICT q_base, const float* HWY_RESTRICT q_scales,
    const int8_t* const* HWY_RESTRICT block_tiles, float att_cap,
    float one_over_cap, hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query,
    hwy::Span<const size_t> min_start_pos_per_group,
    hwy::Span<const size_t> max_start_pos_per_group,
    hwy::Span<const size_t> min_last_pos_per_group,
    hwy::Span<const size_t> max_last_pos_per_group,
    float* HWY_RESTRICT softmax_buf, float* HWY_RESTRICT block_max) {
  constexpr size_t kBf16Lanes = kRegBytes / sizeof(hwy::bfloat16_t);
  constexpr size_t kStepsPerTile = KVCache::kTileSize / kBf16Lanes;
  constexpr size_t kNumQueriesPerGroup = 8;
  HWY_DASSERT(min_start_pos_per_group.size() ==
              hwy::DivCeil(q_count, kNumQueriesPerGroup));

  std::fill(block_max, block_max + q_count, kMaskedLogitVal);
  for (size_t step = 0; step < actual_steps; step += kStepsPerTile) {
    const size_t sub_count = std::min(kStepsPerTile, actual_steps - step);
    const size_t tile_offset = step * kBf16Lanes;

    auto run_group = [&]<size_t kNumQueries>(size_t q) HWY_ATTR {
      const size_t group = q / kNumQueriesPerGroup;
      QKTile32QueryGroupInt8Opt<kNumQueries, kRegBytes, kHasSoftCap>(
          position + tile_offset, sub_count, qkv_dim, q_base + q * qkv_dim,
          q_scales + q, block_tiles[step / kStepsPerTile], att_cap,
          one_over_cap, min_start_pos_per_group[group],
          max_start_pos_per_group[group], min_last_pos_per_group[group],
          max_last_pos_per_group[group], start_pos_per_query.data() + q,
          last_pos_per_query.data() + q,
          softmax_buf + q * kArmBlockSizeInt8 + tile_offset, block_max + q);
    };

    size_t q = 0;
    for (; q + 8 <= q_count; q += 8) {
      run_group.template operator()<8>(q);
    }
    if (q + 4 <= q_count) {
      run_group.template operator()<4>(q);
      q += 4;
    }
    if (q + 2 <= q_count) {
      run_group.template operator()<2>(q);
      q += 2;
    }
    if (q < q_count) {
      run_group.template operator()<1>(q);
    }
  }
}

// `TileFlashAttentionSVBlockInt8` for one group of 8 channels, if the V of all
// tiles in the block are `kv_tile_stride_bytes` apart. This replaces the
// pointer lookup per 8 tokens and allows prefetching the next tiles.
template <size_t kNumQueryPairs>
HWY_INLINE void TileFlashAttentionSVChannelGroupInt8ContiguousOpt(
    size_t q_base_idx, size_t actual_q_count, size_t ch_base,
    float* HWY_RESTRICT att_out, size_t att_out_stride,
    const int8_t* HWY_RESTRICT v_block_base, size_t kv_tile_stride_bytes,
    size_t num_groups, const uint8_t* HWY_RESTRICT q_weights_pre,
    const float* HWY_RESTRICT w_scales_pre) {
  using DI8 = hn::Full128<int8_t>;
  const DI8 di8;
  using VI8 = hn::Vec<DI8>;
  const hn::Full128<uint8_t> du8;
  using DI32 = hn::Full128<int32_t>;
  const DI32 di32;
  using VI32 = hn::Vec<DI32>;
  using DF4 = hn::Full128<float>;
  const DF4 df4;
  using VF4 = hn::Vec<DF4>;

  static_assert(kNumQueryPairs >= 1 && kNumQueryPairs <= 4);
  constexpr size_t kTileSize = KVCache::kTileSize;
  constexpr size_t kGroupsPerTile = kTileSize / 8;
  static_assert(kGroupsPerTile == 4);
  // Bytes of V per 8 tokens, and of Q weights (4 query pairs) per 8 tokens.
  constexpr size_t kVBytes = 8 * 8;
  constexpr size_t kQWeightBytes = 4 * 16;
  // Measured on Arm Neoverse V2 to hide L2/DRAM tile fetch latency across the
  // 4-group unrolled tile body.
  constexpr size_t kPrefetchTiles = 2;

  VI32 acc00 = hn::Zero(di32), acc01 = hn::Zero(di32), acc02 = hn::Zero(di32),
       acc03 = hn::Zero(di32);
  VI32 acc10 = hn::Zero(di32), acc11 = hn::Zero(di32), acc12 = hn::Zero(di32),
       acc13 = hn::Zero(di32);
  VI32 acc20 = hn::Zero(di32), acc21 = hn::Zero(di32), acc22 = hn::Zero(di32),
       acc23 = hn::Zero(di32);
  VI32 acc30 = hn::Zero(di32), acc31 = hn::Zero(di32), acc32 = hn::Zero(di32),
       acc33 = hn::Zero(di32);

  auto accumulate = [&](const int8_t* HWY_RESTRICT v,
                        const uint8_t* HWY_RESTRICT q_weights) HWY_ATTR {
    const VI8 B0 = hn::LoadU(di8, v + 0 * 16);
    const VI8 B1 = hn::LoadU(di8, v + 1 * 16);
    const VI8 B2 = hn::LoadU(di8, v + 2 * 16);
    const VI8 B3 = hn::LoadU(di8, v + 3 * 16);
    auto load_A = [&](size_t idx)
                      HWY_ATTR { return hn::LoadU(du8, q_weights + idx * 16); };
    Accumulate4x4Grid<static_cast<int>(kNumQueryPairs * 2)>(
        di32, load_A, B0, B1, B2, B3, acc00, acc01, acc02, acc03, acc10, acc11,
        acc12, acc13, acc20, acc21, acc22, acc23, acc30, acc31, acc32, acc33);
  };
  auto prefetch_tile = [](const int8_t* v) HWY_ATTR {
    hwy::Prefetch(v + 0 * kVBytes);
    hwy::Prefetch(v + 1 * kVBytes);
    hwy::Prefetch(v + 2 * kVBytes);
    hwy::Prefetch(v + 3 * kVBytes);
  };

  const int8_t* HWY_RESTRICT v_ch_base = v_block_base + ch_base * kTileSize;
  const size_t num_full_tiles = num_groups / kGroupsPerTile;
  if (num_full_tiles >= 1) prefetch_tile(v_ch_base);
  if (num_full_tiles >= 2) prefetch_tile(v_ch_base + kv_tile_stride_bytes);
  for (size_t tile_idx = 0; tile_idx < num_full_tiles; ++tile_idx) {
    const int8_t* HWY_RESTRICT v_ptr =
        v_ch_base + tile_idx * kv_tile_stride_bytes;
    const uint8_t* HWY_RESTRICT q_w_ptr =
        q_weights_pre + tile_idx * (kGroupsPerTile * kQWeightBytes);
    if (tile_idx + kPrefetchTiles < num_full_tiles) {
      prefetch_tile(v_ptr + kPrefetchTiles * kv_tile_stride_bytes);
    }
    accumulate(v_ptr + 0 * kVBytes, q_w_ptr + 0 * kQWeightBytes);
    accumulate(v_ptr + 1 * kVBytes, q_w_ptr + 1 * kQWeightBytes);
    accumulate(v_ptr + 2 * kVBytes, q_w_ptr + 2 * kQWeightBytes);
    accumulate(v_ptr + 3 * kVBytes, q_w_ptr + 3 * kQWeightBytes);
  }
  const size_t rem_groups = num_groups % kGroupsPerTile;
  if (rem_groups > 0) {
    const int8_t* HWY_RESTRICT v_ptr =
        v_ch_base + num_full_tiles * kv_tile_stride_bytes;
    const uint8_t* HWY_RESTRICT q_w_ptr =
        q_weights_pre + num_full_tiles * (kGroupsPerTile * kQWeightBytes);
    for (size_t g = 0; g < rem_groups; ++g) {
      accumulate(v_ptr + g * kVBytes, q_w_ptr + g * kQWeightBytes);
    }
  }

  auto dequant_and_store = [&](size_t pair, VI32 acc0, VI32 acc1, VI32 acc2,
                               VI32 acc3) HWY_ATTR {
    const size_t q0 = pair * 2;
    const size_t q1 = q0 + 1;
    const bool has_q1 = q1 < actual_q_count;

    // {scale0, scale0, scale1, scale1}
    const VF4 scale = hn::ConcatLowerLower(
        df4, hn::Set(df4, has_q1 ? w_scales_pre[q1] : 0.0f),
        hn::Set(df4, w_scales_pre[q0]));
    const VF4 c0 = hn::Mul(hn::ConvertTo(df4, acc0), scale);
    const VF4 c1 = hn::Mul(hn::ConvertTo(df4, acc1), scale);
    const VF4 c2 = hn::Mul(hn::ConvertTo(df4, acc2), scale);
    const VF4 c3 = hn::Mul(hn::ConvertTo(df4, acc3), scale);

    // The lower half of each vector belongs to q0, the upper half to q1.
    auto add_to_row = [&](size_t q, VF4 lo, VF4 hi) HWY_ATTR {
      float* HWY_RESTRICT out =
          att_out + (q_base_idx + q) * att_out_stride + ch_base;
      const VF4 cur_lo = hn::LoadU(df4, out + 0);
      const VF4 cur_hi = hn::LoadU(df4, out + 4);
      hn::StoreU(hn::Add(cur_lo, lo), df4, out + 0);
      hn::StoreU(hn::Add(cur_hi, hi), df4, out + 4);
    };
    add_to_row(q0, hn::ConcatLowerLower(df4, c1, c0),
               hn::ConcatLowerLower(df4, c3, c2));
    if (has_q1) {
      add_to_row(q1, hn::ConcatUpperUpper(df4, c1, c0),
                 hn::ConcatUpperUpper(df4, c3, c2));
    }
  };

  if constexpr (kNumQueryPairs >= 1) {
    dequant_and_store(0, acc00, acc01, acc02, acc03);
  }
  if constexpr (kNumQueryPairs >= 2) {
    dequant_and_store(1, acc10, acc11, acc12, acc13);
  }
  if constexpr (kNumQueryPairs >= 3) {
    dequant_and_store(2, acc20, acc21, acc22, acc23);
  }
  if constexpr (kNumQueryPairs >= 4) {
    dequant_and_store(3, acc30, acc31, acc32, acc33);
  }
}

// `kNumQueryPairs` must be `actual_q_count / 2`, rounded up. Out-of-line
// (`HWY_NOINLINE`) to keep the driver stack frame small and avoid register
// pressure interfering with the baseline path.
template <size_t kNumQueryPairs>
HWY_NOINLINE void TileFlashAttentionSVBlockInt8ContiguousOpt(
    size_t q_base_idx, size_t actual_q_count, size_t qkv_dim,
    const float* HWY_RESTRICT scales_old, float* HWY_RESTRICT att_out,
    size_t att_out_stride, const int8_t* HWY_RESTRICT v_block_base,
    size_t kv_tile_stride_bytes, size_t num_groups,
    const uint8_t* HWY_RESTRICT q_weights_pre,
    const float* HWY_RESTRICT w_scales_pre) {
  static_assert(kNumQueryPairs >= 1 && kNumQueryPairs <= 4);
  HWY_DASSERT(actual_q_count > 0 &&
              hwy::DivCeil(actual_q_count, size_t{2}) == kNumQueryPairs);
  ScaleAttOutQueriesInt8(q_base_idx, actual_q_count, qkv_dim, scales_old,
                         att_out, att_out_stride);
  for (size_t ch_base = 0; ch_base < qkv_dim; ch_base += 8) {
    TileFlashAttentionSVChannelGroupInt8ContiguousOpt<kNumQueryPairs>(
        q_base_idx, actual_q_count, ch_base, att_out, att_out_stride,
        v_block_base, kv_tile_stride_bytes, num_groups, q_weights_pre,
        w_scales_pre);
  }
}

// Element counts and byte offsets of the scratch buffers used by
// `TileFlashAttentionReturnExpSumsAndMaxLogitsBF16_Impl`, so they can be carved
// out of a single per-worker allocation rather than heap-allocated on every
// call. Mirrors `TileFlashAttentionWorkspaceLayout` in flash_attention.cc.
//
// Each buffer size is defined exactly once, here, and is used both to place the
// buffer and to bound the span over it, so the two cannot drift apart.
// `q_weights` and `w_scales` are only used by the int8 path; `block_max` is
// only allocated when `qk_tile32` is active; `v_scales` and `ln_v_scales` are
// only allocated when single-pass quantization is active, kept off the stack
// because callers may have small stacks.
struct MatrixAccumulationWorkspaceLayout {
  size_t softmax_count, q_weights_count, w_scales_count, block_max_count;
  size_t v_scales_count, ln_v_scales_count;
  size_t softmax_offset, q_weights_offset, w_scales_offset, block_max_offset;
  size_t v_scales_offset, ln_v_scales_offset;
  size_t total_bytes;

  constexpr MatrixAccumulationWorkspaceLayout(size_t q_count, size_t block_size,
                                              bool is_int8, bool need_block_max,
                                              bool need_v_scales)
      : softmax_count(q_count * block_size),
        q_weights_count(is_int8 ? (block_size / 8) * kNumQuantizedPackets * 16
                                : 0),
        w_scales_count(is_int8 ? kNumWeightScales : 0),
        block_max_count(need_block_max ? q_count : 0),
        v_scales_count(need_v_scales ? block_size : 0),
        ln_v_scales_count(need_v_scales ? block_size : 0),
        softmax_offset(0),
        q_weights_offset(
            softmax_offset +
            hwy::RoundUpTo(softmax_count * sizeof(float), HWY_ALIGNMENT)),
        w_scales_offset(
            q_weights_offset +
            hwy::RoundUpTo(q_weights_count * sizeof(uint8_t), HWY_ALIGNMENT)),
        block_max_offset(
            w_scales_offset +
            hwy::RoundUpTo(w_scales_count * sizeof(float), HWY_ALIGNMENT)),
        v_scales_offset(
            block_max_offset +
            hwy::RoundUpTo(block_max_count * sizeof(float), HWY_ALIGNMENT)),
        ln_v_scales_offset(
            v_scales_offset +
            hwy::RoundUpTo(v_scales_count * sizeof(float), HWY_ALIGNMENT)),
        total_bytes(
            ln_v_scales_offset +
            hwy::RoundUpTo(ln_v_scales_count * sizeof(float), HWY_ALIGNMENT)) {}
};

// `kArmInt8Opts` compiles in the kernels selected by
// `ArmInt8FlashAttentionOpts`.
template <size_t kRegBytes, bool kArmInt8Opts, class KV_T, class Q_T>
HWY_ATTR void TileFlashAttentionReturnExpSumsAndMaxLogitsBF16_Impl(
    const hwy::Span<const MatPtrT<KV_T>> kvs, size_t q_count,
    const Q_T* HWY_RESTRICT q_base, hwy::Span<const float> q_scales,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  using BF16 = hwy::bfloat16_t;

  const size_t qkv_dim = att_out.Cols();
  // att_out rows are addressed directly from Row(0) and Stride(), and the SV
  // block processes channels in groups of 8.
  HWY_DASSERT(att_out.Rows() >= q_count);
  HWY_DASSERT(qkv_dim % 8 == 0);
  using DF = hn::CappedTag<float, kRegBytes / sizeof(float)>;
  using DBF = hn::Repartition<hwy::bfloat16_t, DF>;
  using DU = hn::Repartition<uint32_t, DF>;
  const DF df;
  const DBF dbf;
  const DU du;
  using VF = hn::Vec<DF>;
  constexpr size_t kBf16Lanes = kRegBytes / sizeof(BF16);
  const float one_over_cap = 1.0f / att_cap;

  constexpr int kNumQueriesPerLoop = 8;
  constexpr size_t kTileSize = 32;
  constexpr size_t kBlockSize =
      IsInt8<KV_T>() ? kArmBlockSizeInt8 : kArmBlockSizeBf16;
  const size_t kStepsPerTile =
      std::max(size_t(1), KVCache::kTileSize / kBf16Lanes);

  TileAttentionGroupParams preamble(q_count, kNumQueriesPerLoop, kBf16Lanes,
                                    start_pos_per_query, last_pos_per_query,
                                    att_cap, att_out);

  const size_t largest_last_pos = preamble.largest_last_pos;

  const auto min_start_pos_per_group = preamble.min_start_pos_per_group;
  const auto max_start_pos_per_group = preamble.max_start_pos_per_group;
  const auto min_last_pos_per_group = preamble.min_last_pos_per_group;
  const auto max_last_pos_per_group = preamble.max_last_pos_per_group;

  constexpr bool kUseOpts =
      kArmInt8Opts && IsInt8<KV_T>() && hwy::IsSame<Q_T, int8_t>();
  const ArmInt8FlashAttentionOpts opts =
      kUseOpts ? GetArmInt8FlashAttentionOpts() : ArmInt8FlashAttentionOpts{};
  const bool use_qk_tile32 = opts.qk_tile32;
  const bool use_single_pass = opts.single_pass_quant;

  const MatrixAccumulationWorkspaceLayout layout(
      q_count, kBlockSize, IsInt8<KV_T>(), use_qk_tile32, use_single_pass);

  // Use the pre-allocated per-worker workspace when available, resizing up if
  // needed; otherwise fall back to a local allocation.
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

  // The workspace is reused across calls, so buffers that are read before being
  // fully written must be re-initialized here rather than relying on
  // allocation-time initialization. `softmax_buf`, `block_max_buf`,
  // `v_scales_buf`, and `ln_v_scales_buf` are exempt: the main loop below
  // refills `softmax_buf` before every use, `QKBlockInt8Tile32Opt` initializes
  // `block_max_buf` at the start of every block, and
  // `PrepromoteBlockVScalesInt8Opt` refills `v_scales_buf` and
  // `ln_v_scales_buf` for every block.
  //
  // att_out is the IN/OUT accumulator and is not part of the workspace.

  hwy::Span<float> softmax_buf(
      HWY_RCAST_ALIGNED(float*, raw_ptr + layout.softmax_offset),
      layout.softmax_count);

  hwy::Span<uint8_t> q_weights_buf(
      HWY_RCAST_ALIGNED(uint8_t*, raw_ptr + layout.q_weights_offset),
      layout.q_weights_count);
  hwy::Span<float> w_scales_buf(
      HWY_RCAST_ALIGNED(float*, raw_ptr + layout.w_scales_offset),
      layout.w_scales_count);
  hwy::Span<float> block_max_buf(
      HWY_RCAST_ALIGNED(float*, raw_ptr + layout.block_max_offset),
      layout.block_max_count);
  hwy::Span<float> v_scales_buf(
      HWY_RCAST_ALIGNED(float*, raw_ptr + layout.v_scales_offset),
      layout.v_scales_count);
  hwy::Span<float> ln_v_scales_buf(
      HWY_RCAST_ALIGNED(float*, raw_ptr + layout.ln_v_scales_offset),
      layout.ln_v_scales_count);
  if constexpr (IsInt8<KV_T>()) {
    hwy::ZeroBytes(q_weights_buf.data(), q_weights_buf.size());
    hwy::ZeroBytes(w_scales_buf.data(), w_scales_buf.size() * sizeof(float));
  }

  // Tile pointers of the current block, gathered forward-only.
  static_assert(kBlockSize % kTileSize == 0);
  constexpr size_t kBlockTiles = kBlockSize / kTileSize;
  const KV_T* block_tiles[kBlockTiles];
  size_t kv_chunk = 0;
  size_t kv_row = 0;
  size_t position = 0;

  while (position <= largest_last_pos) {
    std::fill(softmax_buf.begin(), softmax_buf.end(), kMaskedLogitVal);
    size_t remaining_tokens = largest_last_pos - position + 1;

    // Blocks start at multiples of kBlockSize, hence on tile boundaries, and
    // may cross chunk boundaries of `kvs`.
    size_t actual_block_size =
        std::min(kBlockSize, hwy::RoundUpTo(remaining_tokens, kBf16Lanes));
    // Only the final block can be partial; it gathers just the tiles it uses.
    // Tiles past the end of `kvs` clamp to its last tile.
    const size_t num_tiles = hwy::DivCeil(actual_block_size, kTileSize);
    GatherKVTiles(kvs, kv_chunk, kv_row,
                  hwy::Span<const KV_T*>(block_tiles, num_tiles));
    // `kv_row` is now one past the last tile. All tiles are consecutive rows of
    // that chunk if it has `num_tiles` rows before `kv_row` and none clamped.
    HWY_MAYBE_UNUSED const bool use_sv_contiguous =
        opts.sv_contiguous && kv_row >= num_tiles &&
        kv_row <= kvs[kv_chunk].Rows();

    size_t actual_steps = actual_block_size / kBf16Lanes;
    const size_t num_groups = actual_block_size / 8;
    HWY_ALIGN GroupInfo group_infos[kBlockSize / 8];
    if constexpr (IsInt8<KV_T>()) {
      for (size_t g = 0; g < num_groups; ++g) {
        const size_t token_in_block = g * 8;
        const size_t token_in_tile = token_in_block % kTileSize;
        const int8_t* tile_base = block_tiles[token_in_block / kTileSize];
        const int8_t* v_tile_base = tile_base + qkv_dim * kTileSize;
        // KV tiles may be only byte-aligned; keep byte pointer to V scales.
        const int8_t* v_scales =
            v_tile_base + qkv_dim * kTileSize + kTileSize * sizeof(BF16);

        group_infos[g] = {v_scales, v_tile_base, token_in_tile};
      }
    }

    if constexpr (kUseOpts) {
      if (use_qk_tile32) {
        auto run_qk = [&]<bool kHasSoftCap>() HWY_ATTR {
          QKBlockInt8Tile32Opt<kRegBytes, kHasSoftCap>(
              q_count, qkv_dim, position, actual_steps, q_base, q_scales.data(),
              block_tiles, att_cap, one_over_cap, start_pos_per_query,
              last_pos_per_query, min_start_pos_per_group,
              max_start_pos_per_group, min_last_pos_per_group,
              max_last_pos_per_group, softmax_buf.data(), block_max_buf.data());
        };
        if (att_cap > 0.0f) {
          run_qk.template operator()<true>();
        } else {
          run_qk.template operator()<false>();
        }
      }
    }

    size_t macro_tile_start_pos = position;

    auto inner_loop_qk = [&]<int kNumQueries>(size_t query_idx,
                                              size_t step_idx) HWY_ATTR {
      size_t loop_idx = query_idx / kNumQueriesPerLoop;
      size_t step_pos = position + step_idx * kBf16Lanes;
      if (step_pos + kBf16Lanes <= min_start_pos_per_group[loop_idx] ||
          step_pos > max_last_pos_per_group[loop_idx]) {
        float* softmax_buf_ptr =
            softmax_buf.data() + query_idx * kBlockSize + step_idx * kBf16Lanes;
        for (size_t q = 0; q < kNumQueries; ++q) {
          for (size_t t = 0; t < kBf16Lanes; ++t) {
            softmax_buf_ptr[q * kBlockSize + t] = kMaskedLogitVal;
          }
        }
        return;
      }

      size_t tile = step_idx / kStepsPerTile;

      const size_t current_pos = macro_tile_start_pos + step_idx * kBf16Lanes;
      const KV_T* tile_base = block_tiles[tile];

      const Q_T* q_group = q_base + query_idx * qkv_dim;

      VF C00 = hn::Zero(df), C01 = hn::Zero(df), C02 = hn::Zero(df),
         C03 = hn::Zero(df);
      VF C10 = hn::Zero(df), C11 = hn::Zero(df), C12 = hn::Zero(df),
         C13 = hn::Zero(df);
      VF C20 = hn::Zero(df), C21 = hn::Zero(df), C22 = hn::Zero(df),
         C23 = hn::Zero(df);
      VF C30 = hn::Zero(df), C31 = hn::Zero(df), C32 = hn::Zero(df),
         C33 = hn::Zero(df);

      QDotKTilexUpTo8MatrixAccumulation<kNumQueries, kRegBytes>(
          df, q_group, tile_base, current_pos, qkv_dim, qkv_dim, C00, C01, C02,
          C03, C10, C11, C12, C13, C20, C21, C22, C23, C30, C31, C32, C33);

      VF x_0_p_0 = hn::Zero(df), x_0_p_1 = hn::Zero(df), x_1_p_0 = hn::Zero(df),
         x_1_p_1 = hn::Zero(df);
      VF x_2_p_0 = hn::Zero(df), x_2_p_1 = hn::Zero(df), x_3_p_0 = hn::Zero(df),
         x_3_p_1 = hn::Zero(df);
      VF x_4_p_0 = hn::Zero(df), x_4_p_1 = hn::Zero(df), x_5_p_0 = hn::Zero(df),
         x_5_p_1 = hn::Zero(df);
      VF x_6_p_0 = hn::Zero(df), x_6_p_1 = hn::Zero(df), x_7_p_0 = hn::Zero(df),
         x_7_p_1 = hn::Zero(df);

      auto pack_queries = [&](VF c_left, VF c_right, VF& x_even,
                              VF& x_odd) HWY_ATTR {
        using D64 = hn::Repartition<uint64_t, decltype(df)>;
        const D64 d64;

        auto c_left_64 = hn::BitCast(d64, c_left);
        auto c_right_64 = hn::BitCast(d64, c_right);

        auto even_scrambled = hn::ConcatEven(d64, c_right_64, c_left_64);
        auto odd_scrambled = hn::ConcatOdd(d64, c_right_64, c_left_64);

        x_even = hn::BitCast(df, even_scrambled);
        x_odd = hn::BitCast(df, odd_scrambled);
      };

      if constexpr (kNumQueries >= 1) {
        pack_queries(C00, C01, x_0_p_0, x_1_p_0);
        pack_queries(C02, C03, x_0_p_1, x_1_p_1);
      }
      if constexpr (kNumQueries >= 3) {
        pack_queries(C10, C11, x_2_p_0, x_3_p_0);
        pack_queries(C12, C13, x_2_p_1, x_3_p_1);
      }
      if constexpr (kNumQueries >= 5) {
        pack_queries(C20, C21, x_4_p_0, x_5_p_0);
        pack_queries(C22, C23, x_4_p_1, x_5_p_1);
      }
      if constexpr (kNumQueries >= 7) {
        pack_queries(C30, C31, x_6_p_0, x_7_p_0);
        pack_queries(C32, C33, x_6_p_1, x_7_p_1);
      }

      if constexpr (IsInt8<KV_T>()) {
        const size_t token_in_tile = current_pos % 32;
        // KV tiles may be only byte-aligned.
        const int8_t* microscaling_scales_k =
            tile_base + 2 * qkv_dim * kTileSize + token_in_tile * sizeof(BF16);

        const hn::Vec<DBF> v_sk_bf16 =
            LoadUnalignedBF16(dbf, microscaling_scales_k);
        const VF v_sk_f_lo = hn::PromoteLowerTo(df, v_sk_bf16);
        const VF v_sk_f_hi = hn::PromoteUpperTo(df, v_sk_bf16);

        auto apply_scales = [&](size_t r, VF& p_even_lo, VF& p_odd_lo,
                                VF& p_even_hi, VF& p_odd_hi) HWY_ATTR {
          float sq_ev = q_scales[query_idx + 2 * r];
          float sq_od = (2 * r + 1 < kNumQueries)
                            ? q_scales[query_idx + 2 * r + 1]
                            : 0.0f;

          const VF scale_ev_lo = hn::Mul(hn::Set(df, sq_ev), v_sk_f_lo);
          const VF scale_od_lo = hn::Mul(hn::Set(df, sq_od), v_sk_f_lo);
          const VF scale_ev_hi = hn::Mul(hn::Set(df, sq_ev), v_sk_f_hi);
          const VF scale_od_hi = hn::Mul(hn::Set(df, sq_od), v_sk_f_hi);

          p_even_lo = hn::Mul(p_even_lo, scale_ev_lo);
          p_odd_lo = hn::Mul(p_odd_lo, scale_od_lo);
          p_even_hi = hn::Mul(p_even_hi, scale_ev_hi);
          p_odd_hi = hn::Mul(p_odd_hi, scale_od_hi);
        };

        if constexpr (kNumQueries >= 1)
          apply_scales(0, x_0_p_0, x_1_p_0, x_0_p_1, x_1_p_1);
        if constexpr (kNumQueries >= 3)
          apply_scales(1, x_2_p_0, x_3_p_0, x_2_p_1, x_3_p_1);
        if constexpr (kNumQueries >= 5)
          apply_scales(2, x_4_p_0, x_5_p_0, x_4_p_1, x_5_p_1);
        if constexpr (kNumQueries >= 7)
          apply_scales(3, x_6_p_0, x_7_p_0, x_6_p_1, x_7_p_1);
      }

      constexpr int kFirstHalfAmountOfQueries = std::min(kNumQueries, 4);
      constexpr int kSecondHalfAmountOfQueries =
          kNumQueries - kFirstHalfAmountOfQueries;
      ApplySoftCap<kFirstHalfAmountOfQueries * 2>(
          df, att_cap, one_over_cap, x_0_p_0, x_0_p_1, x_1_p_0, x_1_p_1,
          x_2_p_0, x_2_p_1, x_3_p_0, x_3_p_1);
      if constexpr (kNumQueries > 4) {
        ApplySoftCap<kSecondHalfAmountOfQueries * 2>(
            df, att_cap, one_over_cap, x_4_p_0, x_4_p_1, x_5_p_0, x_5_p_1,
            x_6_p_0, x_6_p_1, x_7_p_0, x_7_p_1);
      }

      if (current_pos < max_start_pos_per_group[loop_idx] ||
          current_pos + kBf16Lanes - 1 > min_last_pos_per_group[loop_idx]) {
        ApplyMasking<kNumQueries>(
            df, du, current_pos, start_pos_per_query.data() + query_idx,
            last_pos_per_query.data() + query_idx, x_0_p_0, x_0_p_1, x_1_p_0,
            x_1_p_1, x_2_p_0, x_2_p_1, x_3_p_0, x_3_p_1, x_4_p_0, x_4_p_1,
            x_5_p_0, x_5_p_1, x_6_p_0, x_6_p_1, x_7_p_0, x_7_p_1);
      }

      float* softmax_buf_ptr =
          softmax_buf.data() + query_idx * kBlockSize + step_idx * kBf16Lanes;
      auto store_logits = [&](const VF& x_p0, const VF& x_p1,
                              size_t q) HWY_ATTR {
        hn::StoreU(x_p0, df, softmax_buf_ptr + q * kBlockSize + 0);
        hn::StoreU(x_p1, df, softmax_buf_ptr + q * kBlockSize + hn::Lanes(df));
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

    if (!use_qk_tile32) {
      for (size_t step_idx = 0; step_idx < actual_steps; ++step_idx) {
        size_t query_idx = 0;
        for (; query_idx + kNumQueriesPerLoop <= q_count;
             query_idx += kNumQueriesPerLoop) {
          inner_loop_qk.template operator()<kNumQueriesPerLoop>(query_idx,
                                                                step_idx);
        }
        if (query_idx < q_count) {
          size_t rem = q_count - query_idx;
          if (rem >= 8) {
            inner_loop_qk.template operator()<8>(query_idx, step_idx);
            query_idx += 8;
            rem -= 8;
          }
          if (rem >= 4) {
            inner_loop_qk.template operator()<4>(query_idx, step_idx);
            query_idx += 4;
            rem -= 4;
          }
          switch (rem) {
            case 1:
              inner_loop_qk.template operator()<1>(query_idx, step_idx);
              break;
            case 2:
              inner_loop_qk.template operator()<2>(query_idx, step_idx);
              break;
            case 3:
              inner_loop_qk.template operator()<3>(query_idx, step_idx);
              break;
          }
        }
      }
    }

    if constexpr (kUseOpts) {
      if (use_single_pass) {
        PrepromoteBlockVScalesInt8Opt(group_infos, num_groups,
                                      v_scales_buf.data(),
                                      ln_v_scales_buf.data());
      }
    }

    for (size_t q_base_idx = 0; q_base_idx < q_count; q_base_idx += 8) {
      size_t actual_q_count = std::min(size_t(8), q_count - q_base_idx);

      HWY_ALIGN float scales_old[8];
      HWY_ALIGN float q_scales_new[8];
      for (int i = 0; i < 8; ++i) {
        scales_old[i] = 1.0f;
        q_scales_new[i] = 0.0f;
      }

      if (use_single_pass) {
        if constexpr (kUseOpts) {
          UpdateOnlineSoftmaxSinglePassInt8Opt(
              q_base_idx, actual_q_count, position, actual_block_size,
              start_pos_per_query, last_pos_per_query, softmax_buf.data(),
              use_qk_tile32 ? block_max_buf.data() : nullptr,
              v_scales_buf.data(), ln_v_scales_buf.data(), max_logits,
              exp_denominator_sums, scales_old, q_weights_buf.data(),
              w_scales_buf.data());
        }
      } else {
        for (size_t q_offset = 0; q_offset < actual_q_count; ++q_offset) {
          size_t q = q_base_idx + q_offset;
          if (!IsQueryActiveInBlock(start_pos_per_query[q],
                                    last_pos_per_query[q], position,
                                    actual_block_size)) {
            continue;
          }
          float* q_logits = softmax_buf.data() + q * kBlockSize;
          const float block_max =
              use_qk_tile32
                  ? block_max_buf[q]
                  : FindBlockMaxSingleQuery(df, q_logits, actual_block_size);
          if (!(block_max > kMaskedLogitVal)) {
            // Clear stale NaN/-inf logits so SV/quantization multiplying by
            // `q_scales_new[q_offset] == 0.0f` cannot form 0 * NaN / 0 * -inf.
            hwy::ZeroBytes(q_logits, actual_block_size * sizeof(float));
            continue;
          }
          UpdateOnlineSoftmaxSingleQuery(
              df, q_logits, actual_block_size, q, block_max, max_logits,
              exp_denominator_sums, q_offset, scales_old, q_scales_new);
        }
        if constexpr (IsInt8<KV_T>()) {
          QuantizeAndPackSoftmaxProbs(
              df, dbf, q_base_idx, actual_q_count, actual_block_size, qkv_dim,
              q_scales_new, softmax_buf.data(), group_infos,
              q_weights_buf.data(), w_scales_buf.data());
        }
      }

      if constexpr (kUseOpts) {
        if (use_sv_contiguous) {
          auto call_sv_contiguous = [&]<size_t kNumQueryPairs>() HWY_ATTR {
            TileFlashAttentionSVBlockInt8ContiguousOpt<kNumQueryPairs>(
                q_base_idx, actual_q_count, qkv_dim, scales_old, att_out.Row(0),
                att_out.Stride(), block_tiles[0] + qkv_dim * kTileSize,
                kvs[kv_chunk].Stride(), num_groups, q_weights_buf.data(),
                w_scales_buf.data());
          };
          if (actual_q_count > 6) {
            call_sv_contiguous.template operator()<4>();
          } else if (actual_q_count > 4) {
            call_sv_contiguous.template operator()<3>();
          } else if (actual_q_count > 2) {
            call_sv_contiguous.template operator()<2>();
          } else {
            call_sv_contiguous.template operator()<1>();
          }
          continue;
        }
      }

      auto call_sv_block = [&]<int kNumQueries>() HWY_ATTR {
        const GroupInfo* gi_ptr = nullptr;
        size_t n_groups = 0;
        const uint8_t* qw_ptr = nullptr;
        const float* ws_ptr = nullptr;
        if constexpr (IsInt8<KV_T>()) {
          gi_ptr = group_infos;
          n_groups = num_groups;
          qw_ptr = q_weights_buf.data();
          ws_ptr = w_scales_buf.data();
        }
        TileFlashAttentionSVBlock<kNumQueries, kRegBytes, DF, DBF>(
            q_base_idx, block_tiles, actual_steps, qkv_dim, scales_old,
            q_scales_new, softmax_buf.data(), att_out.Row(0), att_out.Stride(),
            gi_ptr, n_groups, qw_ptr, ws_ptr);
      };

      if (actual_q_count >= 8) {
        call_sv_block.template operator()<8>();
      } else if (actual_q_count >= 7) {
        call_sv_block.template operator()<7>();
      } else if (actual_q_count >= 6) {
        call_sv_block.template operator()<6>();
      } else if (actual_q_count >= 5) {
        call_sv_block.template operator()<5>();
      } else if (actual_q_count >= 4) {
        call_sv_block.template operator()<4>();
      } else if (actual_q_count >= 3) {
        call_sv_block.template operator()<3>();
      } else if (actual_q_count >= 2) {
        call_sv_block.template operator()<2>();
      } else if (actual_q_count >= 1) {
        call_sv_block.template operator()<1>();
      }
    }

    position += actual_block_size;
  }
}

// By default, `ArmInt8FlashAttentionOpts` only has an effect on Arm, to avoid
// growing the code for other architectures. Tests may override this.
template <bool kArmInt8Opts = (HWY_ARCH_ARM_A64 != 0), class KV_T, class Q_T>
HWY_ATTR void TileFlashAttentionReturnExpSumsAndMaxLogitsBF16(
    const hwy::Span<const MatPtrT<KV_T>> kvs, size_t q_count,
    const Q_T* HWY_RESTRICT q_base, hwy::Span<const float> q_scales,
    hwy::Span<const size_t> start_pos_per_query,
    hwy::Span<const size_t> last_pos_per_query, float att_cap,
    MatPtrT<float>& att_out, float* HWY_RESTRICT exp_denominator_sums,
    float* HWY_RESTRICT max_logits,
    hwy::AlignedVector<uint8_t>* worker_workspace) {
  constexpr size_t kMaxRegBytes = KVCache::kTileSize * sizeof(hwy::bfloat16_t);
  static_assert(kMaxRegBytes == 64);
#if HWY_HAVE_CONSTEXPR_LANES
  constexpr size_t kRegBytes =
      hn::Lanes(hn::CappedTag<uint8_t, kMaxRegBytes>());
  TileFlashAttentionReturnExpSumsAndMaxLogitsBF16_Impl<kRegBytes, kArmInt8Opts,
                                                       KV_T, Q_T>(
      kvs, q_count, q_base, q_scales, start_pos_per_query, last_pos_per_query,
      att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
#else
  const size_t reg_bytes = hn::Lanes(hn::CappedTag<uint8_t, kMaxRegBytes>());
  if (reg_bytes == 64) {
    TileFlashAttentionReturnExpSumsAndMaxLogitsBF16_Impl<64, kArmInt8Opts, KV_T,
                                                         Q_T>(
        kvs, q_count, q_base, q_scales, start_pos_per_query, last_pos_per_query,
        att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
  } else if (reg_bytes == 32) {
    TileFlashAttentionReturnExpSumsAndMaxLogitsBF16_Impl<32, kArmInt8Opts, KV_T,
                                                         Q_T>(
        kvs, q_count, q_base, q_scales, start_pos_per_query, last_pos_per_query,
        att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
  } else if (reg_bytes == 16) {
    TileFlashAttentionReturnExpSumsAndMaxLogitsBF16_Impl<16, kArmInt8Opts, KV_T,
                                                         Q_T>(
        kvs, q_count, q_base, q_scales, start_pos_per_query, last_pos_per_query,
        att_cap, att_out, exp_denominator_sums, max_logits, worker_workspace);
  } else {
    HWY_ABORT("Unsupported register size %zu bytes", reg_bytes);
  }
#endif
}

}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#endif  // THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_TOGGLE
