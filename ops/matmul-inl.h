// Copyright 2024 Google LLC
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
#include <stdio.h>

#include <cfloat>  // FLT_MAX
#include <vector>

#include "compression/types.h"
#include "ops/matmul.h"      // IWYU pragma: export
#include "util/allocator.h"  // CacheInfo
#include "util/basics.h"
#include "util/mat.h"
#include "util/threading_context.h"
#include "util/zones.h"
#include "hwy/base.h"
#include "hwy/profiler.h"
#include "hwy/timer.h"

// Include guard for (potentially) SIMD code.
#if defined(THIRD_PARTY_GEMMA_CPP_MATMUL_TOGGLE) == defined(HWY_TARGET_TOGGLE)
#ifdef THIRD_PARTY_GEMMA_CPP_MATMUL_TOGGLE
#undef THIRD_PARTY_GEMMA_CPP_MATMUL_TOGGLE
#else
#define THIRD_PARTY_GEMMA_CPP_MATMUL_TOGGLE
#endif

#include "hwy/highway.h"
// After highway.h
#include "compression/compress-inl.h"
#if GEMMA_ONEDNN_BRGEMM
#include "ops/brgemm-inl.h"
#endif  // GEMMA_ONEDNN_BRGEMM
#if GEMMA_ONEDNN_MATMUL
#include "ops/onednn_matmul-inl.h"
#endif  // GEMMA_ONEDNN_MATMUL

HWY_BEFORE_NAMESPACE();
namespace gcpp {
namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

// Like hn::PromoteOddTo, but uses assembly to avoid an extra vector register.
template <class DF, class DBF = hn::Repartition<BF16, DF>>
static hn::VFromD<DF> FastPromoteOddTo(DF df, hn::VFromD<DBF> vbf) {
  // Promoting odd means clearing the lower 16 bits. Doing this via AND
  // requires a second input vector, which we prefer to avoid due to high
  // register pressure. Unfortunately `hn::IfThenElseZero` and
  // `IfThenZeroElse` are 'optimized' back to AND, hence resort to assembly.
  // Note that SVE also has separate mask registers, but it anyway uses the
  // native BF16 dot product code path.
#if HWY_TARGET < HWY_AVX2
  const hn::Repartition<uint16_t, decltype(df)> du16;
  const auto odd = static_cast<__mmask32>(0xAAAAAAAAu);  // 10..10 (32 lanes)
  // In-out because this is called after PromoteEvenTo, when we can clobber
  // the original bf16 input.
  auto u16 = hn::BitCast(du16, vbf).raw;
  // Odd u16 lanes are set to the input and even lanes are zero.
  asm("vmovdqu16 %[U16], %[U16]%{%[ODD]%}%{z%};"
      : [U16] "+v"(u16)    // AVX-512 reg
      : [ODD] "Yk"(odd));  // mask reg except k0 (not writable)
  return hn::BitCast(df, hn::VFromD<decltype(du16)>{u16});
#else
  return hn::PromoteOddTo(df, vbf);
#endif
}

// Converts from float intermediate to/from MatMul output type `TC`.
template <class DC, HWY_IF_F32_D(DC)>
hn::Vec<DC> TCFromF32(DC /*dc*/, hn::Vec<DC> vf) {
  return vf;
}
template <class DC, class DF = hn::Rebind<float, DC>, HWY_IF_BF16_D(DC)>
hn::Vec<DC> TCFromF32(DC dc, hn::Vec<DF> vf) {
  return hn::DemoteTo(dc, vf);
}
template <class DC, HWY_IF_F32_D(DC)>
hn::Vec<DC> F32FromTC(DC /*dc*/, hn::Vec<DC> vc) {
  return vc;
}
template <class DC, class DF = hn::Rebind<float, DC>, HWY_IF_BF16_D(DC)>
hn::Vec<DF> F32FromTC(DC dc, hn::Vec<DC> vc) {
  return hn::PromoteTo(DF(), vc);
}

// Tag classes, passed to `MMKernel::A2C0` to choose between writing one
// (all-K) result to C via `MMStoreHorizontalSumsIntoC`, or accumulating the
// next kc result into `C`.
struct MMSetC {};
struct MMAddC {};

// Stores horizontal sums of up to 16 vectors via transpose.
template <size_t kRowsAC>
class MMStoreHorizontalSumsIntoC {
 public:
  static_assert(kNR == 4);  // for `StoreInterleaved4`

  // Given 16 (`kRowsAC x kNR`) full vectors of 32-bit float, returns four
  // 4-wide float vectors with their horizontal sums.
  // `Crc` are the 16 combinations of an A row vector indexed by `r`, times a
  // transposed B row vector indexed by `c`. Their elements are thus a subset
  // of the terms of the dot product constituting the final `C[r, c]` result.
  // Thus we compute the horizontal sums of each `Crc`. The elements may be
  // permuted because we multiply bf16 via `ReorderWidenMulAccumulate`, but
  // this does not change their horizontal sum.
  template <class DF, class VF = hn::Vec<DF>, class D4 = hn::Full128<float>,
            class V4 = hn::Vec<D4>>
  HWY_INLINE void Reduce4x4(DF df,                           //
                            VF C00, VF C01, VF C02, VF C03,  //
                            VF C10, VF C11, VF C12, VF C13,  //
                            VF C20, VF C21, VF C22, VF C23,  //
                            VF C30, VF C31, VF C32, VF C33,  //
                            V4& sum0, V4& sum1, V4& sum2, V4& sum3) {
    HWY_ALIGN float buf[16 * hn::MaxLanes(df)];
    HWY_LANES_CONSTEXPR const size_t N = hn::Lanes(df);
    // Horizontal reductions (`ReduceSum`) are rather expensive, entailing
    // log(N) operations for vectors of length N. Because `kNR` == 4, we
    // instead use `StoreInterleaved4` for a vector length-agnostic
    // 'transpose': `buf[0, 4 * N)` holds `C00[0], C01[0], C02[0], C03[0],
    // C00[1], C01[1], C02[1], C03[1] .. C00[N-1], C01[N-1], C02[N-1],
    // C03[N-1]`.
    MaybeStoreInterleaved4<0>(df, N, C00, C01, C02, C03, buf);
    MaybeStoreInterleaved4<1>(df, N, C10, C11, C12, C13, buf);
    MaybeStoreInterleaved4<2>(df, N, C20, C21, C22, C23, buf);
    MaybeStoreInterleaved4<3>(df, N, C30, C31, C32, C33, buf);
    // Adding N consecutive V4 yields horizontal sums of Cr0, Cr1, Cr2, Cr3 in
    // the elements of one V4. We have four independent rows `r`, hence the
    // code is effectively unrolled, which increases throughput.
    // Store to four elements per row of `C`.
    // No loop is required because vectors are at least 4*32 bits.
    const D4 d4;
    sum0 = MaybeLoad<0>(d4, N, buf);
    sum1 = MaybeLoad<1>(d4, N, buf);
    sum2 = MaybeLoad<2>(d4, N, buf);
    sum3 = MaybeLoad<3>(d4, N, buf);

    for (size_t lane = 1; lane < N; ++lane) {
      sum0 = MaybeAdd<0>(d4, N, sum0, buf + kNR * lane);
      sum1 = MaybeAdd<1>(d4, N, sum1, buf + kNR * lane);
      sum2 = MaybeAdd<2>(d4, N, sum2, buf + kNR * lane);
      sum3 = MaybeAdd<3>(d4, N, sum3, buf + kNR * lane);
    }
  }

  // Scales the dot-product terms plus `add` (if non-null) and stores the four
  // 4-wide vectors to `C` starting at row 0, column 0. If `tag` is `MMSetC`,
  // the vectors are written as-is (first call, or small K). Otherwise, they
  // are partial sums and are accumulated into C.
  template <class D4, class V4 = hn::Vec<D4>, class Tag, class CView>
  HWY_INLINE void Store(D4 d4, V4 sum0, V4 sum1, V4 sum2, V4 sum3,
                        const float scale, const float* HWY_RESTRICT add,
                        const size_t imc, Tag tag, CView C_MC_NR) const {
    const V4 vscale = hn::Set(d4, scale);
    HWY_ALIGN static constexpr float kZero[4] = {};
    const V4 vadd = hn::Load(d4, add ? add : kZero);
    MaybeScaleAndStore<0>(d4, sum0, vscale, vadd, tag, imc, C_MC_NR);
    MaybeScaleAndStore<1>(d4, sum1, vscale, vadd, tag, imc, C_MC_NR);
    MaybeScaleAndStore<2>(d4, sum2, vscale, vadd, tag, imc, C_MC_NR);
    MaybeScaleAndStore<3>(d4, sum3, vscale, vadd, tag, imc, C_MC_NR);
  }

 private:
  // These helper functions hoist if() out of the main code below. They have
  // no effect if kRow >= kRowsAC.
  template <size_t kRow, class DD, class VD = hn::Vec<DD>>
  static HWY_INLINE void MaybeStoreInterleaved4(DD dd, size_t N, VD Cr0, VD Cr1,
                                                VD Cr2, VD Cr3,
                                                float* HWY_RESTRICT buf) {
    if constexpr (kRow < kRowsAC) {
      hn::StoreInterleaved4(Cr0, Cr1, Cr2, Cr3, dd, buf + 4 * kRow * N);
    }
  }

  // Note: N is the number of lanes in the StoreInterleaved4 vectors, not V4.
  template <size_t kRow, class DF4, class VF4 = hn::Vec<DF4>>
  static HWY_INLINE VF4 MaybeLoad(DF4 df4, size_t N,
                                  const float* HWY_RESTRICT buf) {
    if constexpr (kRow < kRowsAC) {
      return hn::Load(df4, buf + 4 * kRow * N);
    } else {
      return hn::Zero(df4);
    }
  }

  template <size_t kRow, class DF4, class VF4 = hn::Vec<DF4>>
  static HWY_INLINE VF4 MaybeAdd(DF4 df4, size_t N, VF4 sum,
                                 const float* HWY_RESTRICT buf) {
    if constexpr (kRow < kRowsAC) {
      return hn::Add(sum, hn::Load(df4, buf + 4 * kRow * N));
    } else {
      return sum;
    }
  }

  template <size_t kRow, /*deduced:*/ class DF4, class VF4 = hn::Vec<DF4>,
            class Tag, class CView>
  static HWY_INLINE void MaybeScaleAndStore(DF4 df4, VF4 sum, VF4 vscale,
                                            VF4 vadd, Tag, const size_t imc,
                                            CView C_MC_NR) {
    if constexpr (kRow < kRowsAC) {
      using TC = hwy::RemoveCvRef<decltype(C_MC_NR.Row(0)[0])>;
      TC* HWY_RESTRICT pos = C_MC_NR.Row(imc + kRow);
      const hn::Rebind<TC, DF4> dc4;
      if constexpr (hwy::IsSame<Tag, MMAddC>()) {
        vadd = F32FromTC(dc4, hn::Load(dc4, pos));  // load prior value
      } else {
        static_assert(hwy::IsSame<Tag, MMSetC>());
        // vadd remains the bias (added once, the first time we store to C)
      }
      const VF4 out = hn::MulAdd(sum, vscale, vadd);
      hn::Store(TCFromF32(dc4, out), dc4, pos);
    }
  }
};  // MMStoreHorizontalSumsIntoC

// Stateless, wraps member functions.
class MMDecompress {
 public:
  // Decompresses `kNR x kc` from `B[row_b, range_kc.begin()]` to row 0,
  // col 0 of `B_view`. Decompressing SFP is relatively cheap on `AVX3_DL`
  // thanks to its large table lookups, and less so on other targets.
  template <typename TB>
  static StridedViewBF DecompressB(const MatPtrT<TB>& B, const size_t row_b,
                                   const IndexRange& range_kc,
                                   const StridedViewBF B_view) {
    const hn::ScalableTag<BF16> dbf;
    HWY_LANES_CONSTEXPR const size_t NBF = hn::Lanes(dbf);

    // Neither A nor B require padding because `LoopKC` handles remainders.
    if constexpr (hwy::IsSame<TB, BF16>()) {
      return StridedViewBF(B, row_b, range_kc.begin(), range_kc.Num());
    }

    const PackedSpan<const TB> B_span = B.PaddedSpan();

    const size_t kc = range_kc.Num();
    const size_t col0 = range_kc.begin();

    for (size_t r = 0; r < kNR; ++r) {
      const size_t packed_ofs = (row_b + r) * B.Stride() + col0;
      BF16* HWY_RESTRICT to = B_view.Row(r);
      DecompressAndZeroPad(dbf, B_span, packed_ofs, to, kc);
      // Verify that we zero-padded.
      if constexpr (HWY_IS_DEBUG_BUILD) {
        for (size_t i = kc; i < hwy::RoundUpTo(kc, NBF); ++i) {
          HWY_DASSERT(hwy::ConvertScalarTo<float>(to[i]) == 0.0f);
        }
      }
    }
    return B_view;
  }

  template <typename TA>
  static HWY_INLINE StridedViewBF MaybeDecompressA(const MatPtrT<TA>& A,
                                                   MMAutoTune<MMParA>& autotune,
                                                   const MatMulEnv& env,
                                                   MMOptions options) {
    if constexpr (IsBF16<TA>()) {
      // We can use a view, regardless of columns/padding, because
      // `MMKernel::LoopKC` supports non-vector multiples.
      return StridedViewBF(A, 0, 0, A.Cols());
    } else {
      // Always decompress. To reduce code size/compile time, we no longer
      // support a separate F32 kernel; most A are already BF16. We also only
      // have a single MMEntireA.
      HWY_ASSERT(options.cluster_idx == 0);
      const StridedViewBF A_view = env.A_BF.A(A.Extents());
      AutotuneDecompressA(A, A_view, autotune, env, options);
      return A_view;
    }
  }

 private:
  // Decompresses all `M x K` from `A` into padded BF16 `A_view`.
  static HWY_NOINLINE void DecompressA(const MatPtrT<float>& A,
                                       const StridedViewBF A_view,
                                       MMAutoTune<MMParA>& autotune,
                                       MMParA par_a, const MatMulEnv& env,
                                       const MMOptions& options) {
    const IndexRange all_M(0, A.Rows());
    const IndexRange all_K(0, A.Cols());
    HWY_DASSERT(all_K.Num() == A_view.Cols());

    const hn::ScalableTag<BF16> dbf;
    const size_t NBF = hn::Lanes(dbf);

    const auto zone = env.ctx.profiler_zones.Get(Zones::kMMDecompressA);

    const auto do_range =
        [&](const IndexRange& range_M, const IndexRange& range_K, size_t worker)
            HWY_ATTR {
              MMZone mm_zone;
              mm_zone.MaybeEnter(worker, zone, env, &autotune);

              const size_t col0 = range_K.begin();
              const size_t cols = range_K.Num();
              // Must be a vector multiple, or the last range before row
              // padding, otherwise `DecompressAndZeroPad` overwrites neighbors.
              HWY_DASSERT(cols % NBF == 0 || range_K.end() == A.Cols());
              for (size_t row_a : range_M) {
                const PackedSpan<const float> from =
                    MakeSpan(A.Row(row_a) + col0, cols);
                BF16* HWY_RESTRICT to = A_view.Row(row_a) + col0;
                DecompressAndZeroPad(dbf, from, 0, to, cols);
                // Verify that we zero-padded.
                if constexpr (HWY_IS_DEBUG_BUILD) {
                  for (size_t i = cols; i < hwy::RoundUpTo(cols, NBF); ++i) {
                    HWY_DASSERT(hwy::ConvertScalarTo<float>(to[i]) == 0.0f);
                  }
                }
              }
            };

    switch (par_a) {
      case MMParA::kNone:
        do_range(all_M, all_K, env.ctx.Worker(options.cluster_idx));
        break;

      case MMParA::kK1:
      case MMParA::kK2:
      case MMParA::kK4: {
        const size_t inner_tasks = static_cast<size_t>(par_a);
        // At least one vector, otherwise DecompressAndZeroPad will add
        // padding, which might overwrite neighboring tasks. Also a whole cache
        // line to avoid false sharing.
        const size_t multiple_K =
            HWY_MAX(NBF, env.ctx.cache_info.LineBytes() / sizeof(BF16));

        DispatchParallelism(options.parallelism, [&](const auto& parallel) {
          parallel.ForN(env.ctx, all_K, multiple_K, inner_tasks,
                        options.cluster_idx,
                        [&](const IndexRange& range_K, size_t worker) {
                          do_range(all_M, range_K, worker);
                        });
        });
        break;
      }
      case MMParA::kM:
        DispatchParallelism(options.parallelism, [&](const auto& parallel) {
          parallel.ForRangeMC(env.ctx, all_M, options.cluster_idx,
                              [&](size_t row_a, size_t worker) {
                                do_range(IndexRange(row_a, row_a + 1), all_K,
                                         worker);
                              });
        });
        break;
    }
  }

  // Autotuning wrapper for `DoDecompressA`.
  static HWY_INLINE void AutotuneDecompressA(const MatPtrT<float>& A,
                                             const StridedViewBF A_view,
                                             MMAutoTune<MMParA>& autotune,
                                             const MatMulEnv& env,
                                             const MMOptions& options) {
    if (HWY_LIKELY(autotune.Best())) {
      return DecompressA(A, A_view, autotune, *autotune.Best(), env, options);
    }

    // First call: generate candidates.
    if (HWY_UNLIKELY(!autotune.HasCandidates())) {
      const MMParA other = (A.Rows() == 1) ? MMParA::kNone : MMParA::kM;
      std::vector<MMParA> candidates = {MMParA::kK1, MMParA::kK2, MMParA::kK4,
                                        other};
      autotune.SetCandidates(candidates);
    }

    const MMParA& par_a = autotune.NextConfig();
    const uint64_t t0 = hwy::timer::Start();
    DecompressA(A, A_view, autotune, par_a, env, options);
    const uint64_t t1 =
        env.have_timer_stop ? hwy::timer::Stop() : hwy::timer::Start();
    const uint64_t min_elapsed = autotune.NotifyTicks(t1 - t0);
    if (HWY_UNLIKELY(env.print_measurement && autotune.ShouldPrint())) {
      fprintf(stderr, "%s,%7.3f\n", StringFromParA(par_a),
              static_cast<double>(min_elapsed) /
                  hwy::platform::InvariantTicksPerSecond() * 1E6);
    }
  }
};  // MMDecompress

// Unpacks 16 packed 4-bit bytes into 32 unsigned nibble bytes [lo[0..15],
// hi[0..15]] in a 256-bit vector. Shifting 16-bit lanes by 4 before masking
// with 0x0F extracts every byte's high nibble in both endiannesses and saves
// an extra bitwise AND.
template <class DU8>
static HWY_INLINE HWY_ATTR hn::Vec<DU8> UnpackNibbles32(
    const uint8_t* HWY_RESTRICT ptr, const DU8 du8,
    const hn::Vec<DU8> mask_0f) {
  const hn::Half<DU8> du8_16;
  const hn::Repartition<uint16_t, decltype(du8_16)> du16_8;
  const auto raw = hn::LoadU(du8_16, ptr);
  const auto raw_hi =
      hn::BitCast(du8_16, hn::ShiftRight<4>(hn::BitCast(du16_8, raw)));
  return hn::And(hn::Combine(du8, raw_hi, raw), mask_0f);
}

// x86 SSSE3..AVX3_SPR lack native 1-op i8*i8 dot products, so they use biased
// u8*i8 (1x vpdpbusd on AVX3_DL..SPR, or pmaddubsw + pmaddwd on SSSE3..AVX3).
// AVX10_2 (vpdpbssd), NEON (sdot), SVE (svdot), SSE2, EMU128, ... use i8*i8.
#undef GEMMA_BLOCK4_USE_U8I8
#if HWY_TARGET > HWY_AVX10_2 && HWY_TARGET <= HWY_SSSE3
#define GEMMA_BLOCK4_USE_U8I8 1
#else
#define GEMMA_BLOCK4_USE_U8I8 0
#endif

// 4-bit weights are unpacked as uint8_t: Q4_0 always uses biased [0, 15]
// (bias 8, saving nibble-offset subs on all targets); MxFp4 uses biased
// 2*E2M1+12 in [0, 24] (bias 12) when GEMMA_BLOCK4_USE_U8I8 and signed 2*E2M1
// in [-12, 12] (bias 0, BitCast to uint8_t) otherwise.
template <class DI32, class VU8, class VI8>
static HWY_INLINE HWY_ATTR auto Dot4Bit32(
    const DI32 di32, const VU8 b, const VI8 a) {
#if GEMMA_BLOCK4_USE_U8I8 && HWY_TARGET <= HWY_AVX3_DL
  return hn::SumOfMulQuadAccumulate(di32, b, a, hn::Zero(di32));
#elif GEMMA_BLOCK4_USE_U8I8
  // Defer WidenMulPairwiseAdd (vpmaddwd) until after TransposeReduce4's two
  // int16_t stages (1 vpmaddwd instead of 4 per row); 8 * 24 * 128 <= 32767.
  const hn::Repartition<int16_t, DI32> di16;
  return hn::SatWidenMulPairwiseAdd(di16, b, a);
#else
  const hn::Repartition<int8_t, DI32> di8;
  return hn::SumOfMulQuadAccumulate(di32, hn::BitCast(di8, b), a,
                                    hn::Zero(di32));
#endif
}

template <class DI32, class VU8, class VI8>
static HWY_INLINE HWY_ATTR hn::Vec<DI32> Dot4Bit16x2(
    const DI32 di32, const VU8 b_low, const VU8 b_high, const VI8 a_low,
    const VI8 a_high) {
#if GEMMA_BLOCK4_USE_U8I8 && HWY_TARGET <= HWY_AVX3_DL
  const auto acc_low =
      hn::SumOfMulQuadAccumulate(di32, b_low, a_low, hn::Zero(di32));
  return hn::SumOfMulQuadAccumulate(di32, b_high, a_high, acc_low);
#elif GEMMA_BLOCK4_USE_U8I8
  const hn::Repartition<int16_t, DI32> di16;
  // Pair sums <= 6144, so p_low + p_high <= 12288 < 32767 shares one pmaddwd.
  const auto p_low = hn::SatWidenMulPairwiseAdd(di16, b_low, a_low);
  const auto p_high = hn::SatWidenMulPairwiseAdd(di16, b_high, a_high);
  return hn::WidenMulPairwiseAdd(di32, hn::Add(p_low, p_high),
                                 hn::Set(di16, 1));
#else
  const hn::Repartition<int8_t, DI32> di8;
  const auto acc_low = hn::SumOfMulQuadAccumulate(
      di32, hn::BitCast(di8, b_low), a_low, hn::Zero(di32));
  return hn::SumOfMulQuadAccumulate(di32, hn::BitCast(di8, b_high), a_high,
                                    acc_low);
#endif
}

// Format adapter traits for 32-element 4-bit block-quantized B streams.
// Defined at namespace scope because GCC rejects explicit full template
// specializations inside class MMKernel.
template <typename TB>
struct Block4Traits;

template <>
struct Block4Traits<Q4_0Stream> {
  struct Unused {};
  static constexpr size_t kBlockSize = Q4_0Stream::kBlockSize;
  static constexpr size_t kBlockBytes = Q4_0Stream::kBlockBytes;
  static constexpr float kPostScale = 1.0f;
  static constexpr int32_t kBias = 8;
  static constexpr int32_t kMaxBiasedWeight = 15;

  template <class DU8>
  static constexpr Unused UnpackConst(const DU8) {
    return {};
  }

  template <class DF4>
  static HWY_INLINE HWY_ATTR hn::Vec<DF4> LoadScales4(
      const DF4 df4, const uint8_t* HWY_RESTRICT blk0,
      const uint8_t* HWY_RESTRICT blk1, const uint8_t* HWY_RESTRICT blk2,
      const uint8_t* HWY_RESTRICT blk3) {
    const hn::Repartition<hwy::bfloat16_t, DF4> dbf;
    using VBF = hn::Vec<decltype(dbf)>;
    using ScaleT = Q4_0Stream::ScaleT;
    ScaleT sb0_bf, sb1_bf, sb2_bf, sb3_bf;
    hwy::CopyBytes(blk0, &sb0_bf, sizeof(ScaleT));
    hwy::CopyBytes(blk1, &sb1_bf, sizeof(ScaleT));
    hwy::CopyBytes(blk2, &sb2_bf, sizeof(ScaleT));
    hwy::CopyBytes(blk3, &sb3_bf, sizeof(ScaleT));
    // Ordered (0, 2, 1, 3) to match TransposeReduce4 output lanes.
    const VBF v_bf16 =
        hn::Dup128VecFromValues(dbf, sb0_bf, sb2_bf, sb1_bf, sb3_bf, ScaleT(),
                                ScaleT(), ScaleT(), ScaleT());
    return hn::PromoteLowerTo(df4, v_bf16);
  }

  template <class DU8>
  static HWY_INLINE HWY_ATTR hn::Vec<DU8> UnpackBlock32(
      const uint8_t* HWY_RESTRICT blk, const DU8 du8,
      const hn::Vec<DU8> mask_0f, Unused) {
    return UnpackNibbles32(blk + sizeof(Q4_0Stream::ScaleT), du8, mask_0f);
  }

  static HWY_INLINE HWY_ATTR void UnpackBlock16(
      const uint8_t* HWY_RESTRICT blk, const hn::Full128<uint8_t> du8,
      const hn::Vec<hn::Full128<uint8_t>> mask_0f, Unused,
      hn::Vec<hn::Full128<uint8_t>>& low, hn::Vec<hn::Full128<uint8_t>>& high) {
    const hn::Vec<hn::Full128<uint8_t>> raw =
        hn::LoadU(du8, blk + sizeof(Q4_0Stream::ScaleT));
    low = hn::And(raw, mask_0f);
    high = hn::ShiftRight<4>(raw);
  }
};

template <>
struct Block4Traits<MxFp4Stream> {
  static constexpr size_t kBlockSize = MxFp4Stream::kBlockSize;
  static constexpr size_t kBlockBytes = MxFp4Stream::kBlockBytes;
  static constexpr int32_t kBias = GEMMA_BLOCK4_USE_U8I8 ? 12 : 0;
  static constexpr int32_t kMaxBiasedWeight = GEMMA_BLOCK4_USE_U8I8 ? 24 : 12;
  static_assert(sizeof(MxFp4Stream) == kBlockBytes);
  static_assert(kMaxKC % kBlockSize == 0);
  // Pre-attenuate E8M0 block scales by 2^-23 in LoadScales4 so accumulating
  // across up to kMaxKC / kBlockSize = 192 blocks at e8m0 = 254 (2^127) and
  // max |dot_f| = 32 * 127 * 12 = 48768 stays <= 1.90e38 < FLT_MAX, while
  // e8m0 = 1 (2^-126 -> 2^-149) stays exact in IEEE-754 float. Compensate here
  // by 0.5f * 2^23 = 2^22 (including the 0.5f factor for the 2 * E2M1 LUT).
  static constexpr float kPreScale = 1.1920928955078125e-7f;  // 2^-23
  static constexpr float kPostScale = 4194304.0f;             // 0.5 * 2^23
  static_assert(static_cast<double>(kMaxKC / kBlockSize) *
                        (static_cast<double>(kBlockSize) * 127.0 * 12.0) *
                        (1.7014118346046923e38 *
                         static_cast<double>(kPreScale)) <
                    static_cast<double>(FLT_MAX),
                "kPreScale must prevent sum_r overflow across kMaxKC blocks");
  static_assert(static_cast<double>(kPreScale) *
                    static_cast<double>(kPostScale) ==
                0.5);

  template <class DU8>
  static HWY_INLINE HWY_ATTR hn::Vec<DU8> UnpackConst(const DU8 du8) {
    if constexpr (kBias != 0) {
      // 2 * E2M1 + 12 in [0, 24].
      HWY_ALIGN static constexpr uint8_t kLut2xE2M1Biased[16] = {
          12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
      };
      return hn::LoadDup128(du8, kLut2xE2M1Biased);
    } else {
      // Signed 2 * E2M1 in [-12, 12], BitCast back to int8_t in Dot4Bit*.
      HWY_ALIGN static constexpr int8_t kLut2xE2M1[16] = {
          0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
      };
      const hn::RebindToSigned<DU8> di8;
      return hn::BitCast(du8, hn::LoadDup128(di8, kLut2xE2M1));
    }
  }

  template <class DF4>
  static HWY_INLINE HWY_ATTR hn::Vec<DF4> LoadScales4(
      const DF4 df4, const uint8_t* HWY_RESTRICT blk0,
      const uint8_t* HWY_RESTRICT blk1, const uint8_t* HWY_RESTRICT blk2,
      const uint8_t* HWY_RESTRICT blk3) {
    const hn::RebindToSigned<DF4> di32;
    using VI32 = hn::Vec<decltype(di32)>;
    using MI32 = hn::Mask<decltype(di32)>;
    // Ordered (0, 2, 1, 3) to match TransposeReduce4 output lanes.
    const VI32 v_e = hn::Dup128VecFromValues(
        di32, static_cast<int32_t>(blk0[0]), static_cast<int32_t>(blk2[0]),
        static_cast<int32_t>(blk1[0]), static_cast<int32_t>(blk3[0]));
    // E8M0 codes 0 and 0xFF map to 0.0f (matching MxFp4Codec); codes
    // [1, 254] map to IEEE-754 2^(e - 127) via (e << 23).
    const MI32 valid =
        hn::And(hn::Gt(v_e, hn::Zero(di32)), hn::Lt(v_e, hn::Set(di32, 0xFF)));
    const VI32 bits = hn::IfThenElseZero(valid, hn::ShiftLeft<23>(v_e));
    return hn::Mul(hn::BitCast(df4, bits), hn::Set(df4, kPreScale));
  }

  template <class DU8>
  static HWY_INLINE HWY_ATTR hn::Vec<DU8> UnpackBlock32(
      const uint8_t* HWY_RESTRICT blk, const DU8 du8,
      const hn::Vec<DU8> mask_0f, const hn::Vec<DU8> lut_2x_e2m1) {
    return hn::TableLookupBytes(
        lut_2x_e2m1,
        UnpackNibbles32(blk + sizeof(MxFp4Stream::ScaleT), du8, mask_0f));
  }

  static HWY_INLINE HWY_ATTR void UnpackBlock16(
      const uint8_t* HWY_RESTRICT blk, const hn::Full128<uint8_t> du8,
      const hn::Vec<hn::Full128<uint8_t>> mask_0f,
      const hn::Vec<hn::Full128<uint8_t>> lut_2x_e2m1,
      hn::Vec<hn::Full128<uint8_t>>& low, hn::Vec<hn::Full128<uint8_t>>& high) {
    const hn::Vec<hn::Full128<uint8_t>> raw =
        hn::LoadU(du8, blk + sizeof(MxFp4Stream::ScaleT));
    low = hn::TableLookupBytes(lut_2x_e2m1, hn::And(raw, mask_0f));
    high = hn::TableLookupBytes(lut_2x_e2m1, hn::ShiftRight<4>(raw));
  }
};

#undef GEMMA_BLOCK4_USE_U8I8

// Stateless, wraps member functions. Contains the innermost 2-4 loops.
class MMKernel {
 public:
  template <typename TB>
  static HWY_INLINE bool CanUse4BitKernel(
      const MatPtrT<TB>& B, const MatPtrT<TB>* B2,
      const IndexRangePartition& ranges_kc) {
    if constexpr (IsQ4_0Stream<TB>() || IsMxFp4Stream<TB>()) {
      // Every kc tile starts at ikc * TaskSize(), so checking alignment and
      // kMaxKC once per call ensures all tiles (and B2 in TwoMatMul) take one
      // path without mixing fast and generic paths or violating MxFp4 scaling.
      return B.Stride() % TB::kBlockSize == 0 &&
             (B2 == nullptr || B2->Stride() % TB::kBlockSize == 0) &&
             ranges_kc.TaskSize() <= kMaxKC &&
             (ranges_kc.NumTasks() == 1 ||
              ranges_kc.TaskSize() % TB::kBlockSize == 0);
    }
    return false;
  }

  template <typename TB>
  static HWY_NOINLINE HWY_ATTR void QuantizeA(const StridedViewBF A,
                                              const MMArgs& args,
                                              MMQuantA& qa) {
    using Traits = Block4Traits<TB>;
    static constexpr size_t kBlockSize = Traits::kBlockSize;
    static_assert(kBlockSize == 32);
    const size_t M = args.M;
    const size_t K = A.Cols();
    const size_t num_kc = args.ranges_kc.NumTasks();
    const size_t bias_blocks =
        (Traits::kBias != 0) ? hwy::DivCeil(K, kBlockSize) : 0;
    qa.EnsureCapacity(M, K, bias_blocks, num_kc, args.line_bytes);
    HWY_DASSERT(qa.q_a_stride % kBlockSize == 0);

    if (M == 1 || M * K < 32768) {
      for (size_t r = 0; r < M; ++r) {
        QuantizeARow<TB>(A, args, qa, r);
      }
    } else {
      DispatchParallelism(
          args.options.parallelism, [&](const auto& parallel) HWY_ATTR {
            parallel.ForRangeMC(
                args.env.ctx, IndexRange(0, M), args.options.cluster_idx,
                [&](size_t r, size_t /*worker*/)
                    HWY_ATTR { QuantizeARow<TB>(A, args, qa, r); });
          });
    }
  }

  // Loop over NC/MC/KC, called from the outer loops. The MOMMS B3A2C0 reads
  // `mc x kc` of A, `nc x kc` of B, and updates the `mc x nc` `C_MC_NC`.
  // `CView` is either `RowPtrs<TC>` or `StridedView<TC>`.
  template <typename TB, typename Tag, class CView>
  static void B3A2C0(const StridedViewBF A, const MatPtrT<TB>& B,
                     const IndexRange& range_mc, const IndexRange& range_kc,
                     const IndexRange& range_nc, const MMArgs& args,
                     Tag out_tag, CView C_MC_NC) {
    if constexpr (IsQ4_0Stream<TB>() || IsMxFp4Stream<TB>()) {
      if (HWY_LIKELY(args.quant_a != nullptr)) {
        B3A2C0_4Bit(B, range_mc, range_kc, range_nc, args, out_tag, C_MC_NC);
        return;
      }
    }

    const size_t kc = range_kc.Num();
    const StridedViewBF A_view = A.View(range_mc.begin(), range_kc.begin(), kc);

    // Upper bound on per-worker storage for `kNR` row ranges of B. Stack
    // allocation avoids passing a worker index.
    constexpr size_t B_stride_max =
        kMaxKC + 2 * CacheInfo::MaxLineBytes() / sizeof(BF16);
    HWY_ALIGN BF16 B_storage[kNR * B_stride_max];
    const size_t B_stride =
        Stride(MatPadding::kOdd, kc, sizeof(BF16), args.line_bytes);
    const StridedViewBF B_storage_view(B_storage, kc, B_stride);

    const float scale = args.scale_A * B.Scale();
    for (size_t inc = 0; inc < range_nc.Num(); inc += kNR) {
      // For `add` and `B`, which are global, unlike `C_MC_NC`.
      const size_t row_b = range_nc.begin() + inc;
      const StridedViewBF B_view =
          MMDecompress::DecompressB(B, row_b, range_kc, B_storage_view);
      const CView C_MC_NR = C_MC_NC.View(0, inc, kNR);
      const float* HWY_RESTRICT add = args.add ? args.add + row_b : nullptr;
      A2C0(A_view, B_view, args.mr, range_mc, kc, scale, add, out_tag, C_MC_NR);
    }
  }

  template <typename TB, class CView>
  static void ForeachKC(const StridedViewBF A, const MatPtrT<TB>& B,
                        const IndexRange& range_mc,
                        const IndexRangePartition& ranges_kc,
                        const IndexRange& range_nc, const MMArgs& args,
                        CView C_MC_NC) {
    // Peel off the first iteration of the kc loop: avoid zero-initializing `C`
    // by writing directly into it, and later accumulating into it.
    ranges_kc.VisitFirst([&](const IndexRange& range_kc) {
      B3A2C0(A, B, range_mc, range_kc, range_nc, args, MMSetC(), C_MC_NC);
    });
    ranges_kc.VisitRemaining([&](const IndexRange& range_kc) {
      B3A2C0(A, B, range_mc, range_kc, range_nc, args, MMAddC(), C_MC_NC);
    });
  }

 private:
  // Element-wise multiplies a vector from one row of A with `kNR` vectors,
  // each from a row of transposed B, and adds them to `kNR` fp32 `Cc`
  // vectors. The lanes of `Cc` are thus a subset of the terms of the dot
  // product which is the MatMul result at column `c`.
  //
  // Why elementwise, when most MatMul instead broadcast one element from A and
  // multiply with one element from kr columns in B to obtain kr columns of C?
  // We double the compute throughput on NEON_BF16/SVE/AVX3_ZEN4 by using the
  // bf16 * bf16 + f32 `ReorderWidenMulAccumulate`. However, this involves
  // pairwise adds, whereas the kr-column approach requires that lanes remain
  // separate. Our elementwise approach is fine with pairwise adds because they
  // do not change the horizontal sum. However, horizontal sums can be costly,
  // so we introduce a fast and new(?) vector-length agnostic 'transpose', see
  // `MMAddHorizontalSumsIntoPartial`.
  template <class DBF, class VBF = hn::Vec<DBF>,
            class DF = hn::Repartition<float, DBF>, class VF = hn::Vec<DF>>
  static HWY_INLINE void ElementwiseMulAccNativeBF(DBF dbf, VBF a, VBF b0,
                                                   VBF b1, VBF b2, VBF b3,
                                                   VF& C0, VF& C1, VF& C2,
                                                   VF& C3) {
    // This handles a single row of A, so the horizontal sums of `C0..3` are the
    // (partial) dot products for 4 consecutive values in one row of C.
    static_assert(kNR == 4);

    HWY_DASSERT(HWY_NATIVE_DOT_BF16);

    const DF df;
    VF unused_sum1 = hn::Zero(df);
    // When implemented natively, this op includes 'free' f32 accumulation.
    C0 = hn::ReorderWidenMulAccumulate(df, a, b0, C0, unused_sum1);
    C1 = hn::ReorderWidenMulAccumulate(df, a, b1, C1, unused_sum1);
    C2 = hn::ReorderWidenMulAccumulate(df, a, b2, C2, unused_sum1);
    C3 = hn::ReorderWidenMulAccumulate(df, a, b3, C3, unused_sum1);
    // Ensure unused_sum1 was indeed unused.
    HWY_DASSERT(hn::AllTrue(df, hn::Eq(unused_sum1, hn::Zero(df))));
  }

  // Like `ElementwiseMulAccNativeBF`, but splits BF16 inputs into odd and even
  // f32 for use with FMA. Also handles two rows at a time to hide the FMA
  // latency (we assume 4 cycles and dual-issue) before writing `C00` again.
  template <class DBF, class VBF = hn::Vec<DBF>,
            class DF = hn::Repartition<float, DBF>, class VF = hn::Vec<DF>>
  static HWY_INLINE void ElementwiseMulAccEmuBF(DBF dbf, VBF a0, VBF a1, VF b0o,
                                                VF b0e, VF b1o, VF b1e, VF b2o,
                                                VF b2e, VF b3o, VF b3e, VF& C00,
                                                VF& C01, VF& C02, VF& C03,
                                                VF& C10, VF& C11, VF& C12,
                                                VF& C13) {
    const DF df;
    HWY_DASSERT(!HWY_NATIVE_DOT_BF16);
    // Avoid `ReorderWidenMulAccumulate` because it requires extra adds for
    // the two outputs, and `WidenMulPairwiseAdd` because it wastes an
    // opportunity for a free f32 add via FMA, and `MulOddAdd` because we want
    // to avoid an extra register for a constant. Use scoping to reduce register
    // pressure and avoid spills on 32-register targets. Register usage:
    // 4 for a0, a1, a0e, a1e; 8 for `b*`, 16 for `C*` = 28.
    {
      const VF a0e = hn::PromoteEvenTo(df, a0);
      C00 = hn::MulAdd(a0e, b0e, C00);
      C01 = hn::MulAdd(a0e, b1e, C01);
      C02 = hn::MulAdd(a0e, b2e, C02);
      C03 = hn::MulAdd(a0e, b3e, C03);
    }
    {
      const VF a1e = hn::PromoteEvenTo(df, a1);
      C10 = hn::MulAdd(a1e, b0e, C10);
      C11 = hn::MulAdd(a1e, b1e, C11);
      C12 = hn::MulAdd(a1e, b2e, C12);
      C13 = hn::MulAdd(a1e, b3e, C13);
    }
    {
      const VF a0o = FastPromoteOddTo(df, a0);
      C00 = hn::MulAdd(a0o, b0o, C00);
      C01 = hn::MulAdd(a0o, b1o, C01);
      C02 = hn::MulAdd(a0o, b2o, C02);
      C03 = hn::MulAdd(a0o, b3o, C03);
    }
    {
      const VF a1o = FastPromoteOddTo(df, a1);
      C10 = hn::MulAdd(a1o, b0o, C10);
      C11 = hn::MulAdd(a1o, b1o, C11);
      C12 = hn::MulAdd(a1o, b2o, C12);
      C13 = hn::MulAdd(a1o, b3o, C13);
    }
  }

  // Innermost loop over `kc` columns (typically 1024-4096, not necessarily a
  // multiple of `NBF`) in steps of one vector, for `kRowsAC` rows of `A_view`
  // from range_mc-relative `imc` and `B_view` from row 0 (both at column 0).
  // Updates a `kRowsAC x kNR` tile in `C_MC_NR` starting at row `imc`, column
  // 0. `A` and `B` are always BF16, `C` can be F32 or BF16. `add` is also
  // relative to the C column.
  template <size_t kRowsAC, /*deduced:*/ class Tag, class CView>
  static HWY_INLINE void LoopKC(const StridedViewBF A_view,
                                const StridedViewBF B_view, size_t imc,
                                size_t kc, const float scale,
                                const float* HWY_RESTRICT add, Tag tag,
                                CView C_MC_NR) {
    const hn::ScalableTag<BF16> dbf;
    using VBF = hn::Vec<decltype(dbf)>;
    HWY_LANES_CONSTEXPR const size_t NBF = hn::Lanes(dbf);

    HWY_DASSERT(kRowsAC <= kMaxMR);
    // Rows are aligned to `kMaxMR`, except for the last tile of A.

    // `kRowsAC` rows of A (null for the rest) and `kNR` rows of B.
    static_assert(kNR == 4);
    const BF16* HWY_RESTRICT ar0 = A_view.Row(imc + 0);
    const BF16* HWY_RESTRICT ar1 = kRowsAC > 1 ? A_view.Row(imc + 1) : nullptr;
    const BF16* HWY_RESTRICT ar2 = kRowsAC > 2 ? A_view.Row(imc + 2) : nullptr;
    const BF16* HWY_RESTRICT ar3 = kRowsAC > 3 ? A_view.Row(imc + 3) : nullptr;
    const BF16* HWY_RESTRICT br0 = B_view.Row(0);
    const BF16* HWY_RESTRICT br1 = B_view.Row(1);
    const BF16* HWY_RESTRICT br2 = B_view.Row(2);
    const BF16* HWY_RESTRICT br3 = B_view.Row(3);

    // Neither A nor B are guaranteed to be zero-padded: they might be a view
    // into the left half.

    // Accumulate into f32.
    const hn::Repartition<float, decltype(dbf)> df;
    using VF = hn::Vec<decltype(df)>;
    VF C00 = hn::Zero(df), C01 = hn::Zero(df), C02 = hn::Zero(df),
       C03 = hn::Zero(df), C10 = hn::Zero(df), C11 = hn::Zero(df),
       C12 = hn::Zero(df), C13 = hn::Zero(df), C20 = hn::Zero(df),
       C21 = hn::Zero(df), C22 = hn::Zero(df), C23 = hn::Zero(df),
       C30 = hn::Zero(df), C31 = hn::Zero(df), C32 = hn::Zero(df),
       C33 = hn::Zero(df);

    size_t ikc = 0;
    const HWY_LANES_CONSTEXPR size_t kc_step = NBF;
    if (kc >= kc_step) {
      HWY_UNROLL(1)
      for (; ikc <= kc - kc_step; ikc += kc_step) {
        if constexpr (HWY_NATIVE_DOT_BF16) {
          // NOTE: matmul_test has packed B so that it can call Span. The test
          // cases with non-vector-multiple K require unaligned loads here.
          // However, in actual usage, we should always have padded and thus
          // aligned A and B.
          const VBF b0 = hn::LoadU(dbf, br0 + ikc);
          const VBF b1 = hn::LoadU(dbf, br1 + ikc);
          const VBF b2 = hn::LoadU(dbf, br2 + ikc);
          const VBF b3 = hn::LoadU(dbf, br3 + ikc);

          {
            const VBF a0 = hn::Load(dbf, ar0 + ikc);
            ElementwiseMulAccNativeBF(dbf, a0, b0, b1, b2, b3, C00, C01, C02,
                                      C03);
          }
          if constexpr (kRowsAC > 1) {
            const VBF a1 = hn::Load(dbf, ar1 + ikc);
            ElementwiseMulAccNativeBF(dbf, a1, b0, b1, b2, b3, C10, C11, C12,
                                      C13);
          }
          if constexpr (kRowsAC > 2) {
            const VBF a2 = hn::Load(dbf, ar2 + ikc);
            ElementwiseMulAccNativeBF(dbf, a2, b0, b1, b2, b3, C20, C21, C22,
                                      C23);
          }
          if constexpr (kRowsAC > 3) {
            const VBF a3 = hn::Load(dbf, ar3 + ikc);
            ElementwiseMulAccNativeBF(dbf, a3, b0, b1, b2, b3, C30, C31, C32,
                                      C33);
          }
        } else {  // !HWY_NATIVE_DOT_BF16
          // When both are BF16, it is better to load promote odd/even,
          // because lane-crossing promotion for both might be bottlenecked on
          // shuffles.
          VF b0e, b1e, b2e, b3e, b0o, b1o, b2o, b3o;
          {
            const VBF b0 = hn::LoadU(dbf, br0 + ikc);
            const VBF b1 = hn::LoadU(dbf, br1 + ikc);
            const VBF b2 = hn::LoadU(dbf, br2 + ikc);
            const VBF b3 = hn::LoadU(dbf, br3 + ikc);
            b0e = hn::PromoteEvenTo(df, b0);
            b1e = hn::PromoteEvenTo(df, b1);
            b2e = hn::PromoteEvenTo(df, b2);
            b3e = hn::PromoteEvenTo(df, b3);
            b0o = FastPromoteOddTo(df, b0);
            b1o = FastPromoteOddTo(df, b1);
            b2o = FastPromoteOddTo(df, b2);
            b3o = FastPromoteOddTo(df, b3);
          }

          // Two rows at a time so we have 8 separate dependency chains,
          // sufficient for IPC=2 and 4-cycle latency.
          {
            const VBF a0 = hn::Load(dbf, ar0 + ikc);
            const VBF a1 = kRowsAC > 1 ? hn::Load(dbf, ar1 + ikc) : a0;
            ElementwiseMulAccEmuBF(dbf, a0, a1, b0o, b0e, b1o, b1e, b2o, b2e,
                                   b3o, b3e, C00, C01, C02, C03, C10, C11, C12,
                                   C13);
          }
          if constexpr (kRowsAC > 2) {
            const VBF a2 = hn::Load(dbf, ar2 + ikc);
            const VBF a3 = kRowsAC > 3 ? hn::Load(dbf, ar3 + ikc) : a2;
            ElementwiseMulAccEmuBF(dbf, a2, a3, b0o, b0e, b1o, b1e, b2o, b2e,
                                   b3o, b3e, C20, C21, C22, C23, C30, C31, C32,
                                   C33);
          }
        }
      }
    }

    // Always handle remainders: even though A and B are generally padded, we
    // might have a view into the left half of A and/or B.
    const size_t remaining_kc = kc - ikc;
    HWY_DASSERT(remaining_kc < kc_step);
    if (HWY_UNLIKELY(remaining_kc != 0)) {
      if constexpr (HWY_NATIVE_DOT_BF16) {
        const VBF b0 = hn::LoadN(dbf, br0 + ikc, remaining_kc);
        const VBF b1 = hn::LoadN(dbf, br1 + ikc, remaining_kc);
        const VBF b2 = hn::LoadN(dbf, br2 + ikc, remaining_kc);
        const VBF b3 = hn::LoadN(dbf, br3 + ikc, remaining_kc);

        {
          const VBF a0 = hn::LoadN(dbf, ar0 + ikc, remaining_kc);
          ElementwiseMulAccNativeBF(dbf, a0, b0, b1, b2, b3, C00, C01, C02,
                                    C03);
        }
        if constexpr (kRowsAC > 1) {
          const VBF a1 = hn::LoadN(dbf, ar1 + ikc, remaining_kc);
          ElementwiseMulAccNativeBF(dbf, a1, b0, b1, b2, b3, C10, C11, C12,
                                    C13);
        }
        if constexpr (kRowsAC > 2) {
          const VBF a2 = hn::LoadN(dbf, ar2 + ikc, remaining_kc);
          ElementwiseMulAccNativeBF(dbf, a2, b0, b1, b2, b3, C20, C21, C22,
                                    C23);
        }
        if constexpr (kRowsAC > 3) {
          const VBF a3 = hn::LoadN(dbf, ar3 + ikc, remaining_kc);
          ElementwiseMulAccNativeBF(dbf, a3, b0, b1, b2, b3, C30, C31, C32,
                                    C33);
        }
      } else {  // !HWY_NATIVE_DOT_BF16
        // When both are BF16, it is better to load promote odd/even, because
        // lane-crossing promotion for both might be bottlenecked on shuffles.
        VF b0e, b1e, b2e, b3e, b0o, b1o, b2o, b3o;
        {
          const VBF b0 = hn::LoadN(dbf, br0 + ikc, remaining_kc);
          const VBF b1 = hn::LoadN(dbf, br1 + ikc, remaining_kc);
          const VBF b2 = hn::LoadN(dbf, br2 + ikc, remaining_kc);
          const VBF b3 = hn::LoadN(dbf, br3 + ikc, remaining_kc);
          b0e = hn::PromoteEvenTo(df, b0);
          b1e = hn::PromoteEvenTo(df, b1);
          b2e = hn::PromoteEvenTo(df, b2);
          b3e = hn::PromoteEvenTo(df, b3);
          b0o = FastPromoteOddTo(df, b0);
          b1o = FastPromoteOddTo(df, b1);
          b2o = FastPromoteOddTo(df, b2);
          b3o = FastPromoteOddTo(df, b3);
        }

        // Two rows at a time so we have 8 separate dependency chains,
        // sufficient for IPC=2 and 4-cycle latency.
        {
          const VBF a0 = hn::LoadN(dbf, ar0 + ikc, remaining_kc);
          const VBF a1 =
              kRowsAC > 1 ? hn::LoadN(dbf, ar1 + ikc, remaining_kc) : a0;
          ElementwiseMulAccEmuBF(dbf, a0, a1, b0o, b0e, b1o, b1e, b2o, b2e, b3o,
                                 b3e, C00, C01, C02, C03, C10, C11, C12, C13);
        }
        if constexpr (kRowsAC > 2) {
          const VBF a2 = hn::LoadN(dbf, ar2 + ikc, remaining_kc);
          const VBF a3 =
              kRowsAC > 3 ? hn::LoadN(dbf, ar3 + ikc, remaining_kc) : a2;
          ElementwiseMulAccEmuBF(dbf, a2, a3, b0o, b0e, b1o, b1e, b2o, b2e, b3o,
                                 b3e, C20, C21, C22, C23, C30, C31, C32, C33);
        }
      }
    }  // remaining_kc != 0

    // This is a substantial fraction (about 1/3) of the total time, but is
    // called frequently, so do not add a profiler zone.

    MMStoreHorizontalSumsIntoC<kRowsAC> horz;
    const hn::Full128<float> d4;
    hn::Vec<decltype(d4)> sum0, sum1, sum2, sum3;
    horz.Reduce4x4(df, C00, C01, C02, C03, C10, C11, C12, C13, C20, C21, C22,
                   C23, C30, C31, C32, C33, sum0, sum1, sum2, sum3);
    horz.Store(d4, sum0, sum1, sum2, sum3, scale, add, imc, tag, C_MC_NR);
  }

  // A2C0 in MOMMS terminology updates a `mc x kNR` slice of the output.
  // Calls `LoopKC` for each of `mc` rows of A in steps of `mr`. `A_view` is
  // `mc x kc` and `B_view` is `(kNR x kc)`. All views, including `add`, start
  // at row/col 0.
  template <class Tag, class CView>
  static HWY_INLINE void A2C0(const StridedViewBF A_view,
                              const StridedViewBF B_view, size_t mr,
                              const IndexRange& range_mc, size_t kc,
                              const float scale, const float* HWY_RESTRICT add,
                              Tag tag, CView C_MC_NR) {
    HWY_DASSERT(1 <= mr && mr <= kMaxMR);

    const size_t mc = range_mc.Num();
    size_t imc = 0;

    // M == 1, or x86 with 8 SIMD registers:
    if (HWY_UNLIKELY(mr == 1)) {
      for (; imc < mc; ++imc) {
        LoopKC<1>(A_view, B_view, imc, kc, scale, add, tag, C_MC_NR);
      }
      return;
    }

    // AVX2 (16 registers)
    if (HWY_UNLIKELY(mr == 2)) {
      if (HWY_LIKELY(mc >= 2)) {
        for (; imc <= mc - 2; imc += 2) {
          LoopKC<2>(A_view, B_view, imc, kc, scale, add, tag, C_MC_NR);
        }
      }
      if (HWY_UNLIKELY(imc != mc)) {
        LoopKC<1>(A_view, B_view, imc, kc, scale, add, tag, C_MC_NR);
      }
      return;
    }

    HWY_DASSERT(mr == 4);
    if (HWY_LIKELY(mc >= 4)) {
      for (; imc <= mc - 4; imc += 4) {
        LoopKC<4>(A_view, B_view, imc, kc, scale, add, tag, C_MC_NR);
      }
    }
    const size_t remainder_mc = mc - imc;
    HWY_DASSERT(remainder_mc < 4);
    if (HWY_UNLIKELY(remainder_mc & 2)) {
      LoopKC<2>(A_view, B_view, imc, kc, scale, add, tag, C_MC_NR);
      imc += 2;
    }
    if (HWY_UNLIKELY(remainder_mc & 1)) {
      LoopKC<1>(A_view, B_view, imc, kc, scale, add, tag, C_MC_NR);
      imc += 1;
    }
    HWY_DASSERT(imc == mc);
  }

  template <int32_t kBias>
  static HWY_INLINE HWY_ATTR float QuantizeActivationRow(
      const BF16* HWY_RESTRICT ar, size_t kc, size_t num_blocks,
      int8_t* HWY_RESTRICT q_a_row, int32_t* HWY_RESTRICT bias_sum_row) {
    static constexpr size_t kBlockSize = 32;
    const hn::CappedTag<hwy::bfloat16_t, 16> dbf;
    const hn::Repartition<float, decltype(dbf)> df;
    const hn::Repartition<int32_t, decltype(dbf)> di32;
    const hn::Repartition<int16_t, decltype(dbf)> di16;
    const hn::Repartition<int8_t, decltype(dbf)> di8;
    const hn::Repartition<int64_t, decltype(dbf)> di64;
    using VBF = hn::Vec<decltype(dbf)>;
    using VF = hn::Vec<decltype(df)>;
    using VI32 = hn::Vec<decltype(di32)>;
    using VI16 = hn::Vec<decltype(di16)>;
    using VI8 = hn::Vec<decltype(di8)>;
    HWY_LANES_CONSTEXPR const size_t N_bf = hn::Lanes(dbf);
    HWY_LANES_CONSTEXPR const size_t N_i8 = hn::Lanes(di8);
    HWY_DASSERT(N_i8 == 2 * N_bf);

    VF v_max = hn::Zero(df);
    size_t k = 0;
    for (; k + N_bf <= kc; k += N_bf) {
      const VBF bf = hn::LoadU(dbf, ar + k);
      const VF f0 = hn::PromoteLowerTo(df, bf);
      const VF f1 = hn::PromoteUpperTo(df, bf);
      v_max = hn::Max(v_max, hn::Max(hn::Abs(f0), hn::Abs(f1)));
    }
    if (HWY_UNLIKELY(k < kc)) {
      const VBF bf = hn::LoadN(dbf, ar + k, kc - k);
      const VF f0 = hn::PromoteLowerTo(df, bf);
      const VF f1 = hn::PromoteUpperTo(df, bf);
      v_max = hn::Max(v_max, hn::Max(hn::Abs(f0), hn::Abs(f1)));
    }
    const float max_abs = hn::ReduceMax(df, v_max);

    if (HWY_UNLIKELY(max_abs == 0.0f)) {
      hwy::ZeroBytes(q_a_row, num_blocks * kBlockSize);
      if constexpr (kBias != 0) {
        hwy::ZeroBytes(bias_sum_row, num_blocks * sizeof(int32_t));
      }
      return 0.0f;
    }

    // Pre-scale tiny inputs (e.g. BF16 min normal 2^-126) by 2^24 so
    // 127 / (max_abs * pre_scale) never overflows float to +Inf.
    const bool tiny = HWY_UNLIKELY(max_abs < 1e-35f);
    const float pre_scale = tiny ? 16777216.0f : 1.0f;
    const VF vpre = hn::Set(df, pre_scale);
    const VF vinv_scale = hn::Set(df, 127.0f / (max_abs * pre_scale));
    auto quantize_block = [&](const BF16* HWY_RESTRICT ab,
                              int8_t* HWY_RESTRICT qb, size_t b) HWY_ATTR {
      [[maybe_unused]] hn::Vec<decltype(di64)> v_sum = hn::Zero(di64);
      for (size_t i = 0; i < kBlockSize; i += N_i8) {
        const VBF bf0 = hn::LoadU(dbf, ab + i);
        const VBF bf1 = hn::LoadU(dbf, ab + i + N_bf);

        VF f0 = hn::PromoteLowerTo(df, bf0);
        VF f1 = hn::PromoteUpperTo(df, bf0);
        VF f2 = hn::PromoteLowerTo(df, bf1);
        VF f3 = hn::PromoteUpperTo(df, bf1);
        if (HWY_UNLIKELY(tiny)) {
          f0 = hn::Mul(f0, vpre);
          f1 = hn::Mul(f1, vpre);
          f2 = hn::Mul(f2, vpre);
          f3 = hn::Mul(f3, vpre);
        }

        const VI32 i0 = hn::NearestInt(hn::Mul(f0, vinv_scale));
        const VI32 i1 = hn::NearestInt(hn::Mul(f1, vinv_scale));
        const VI32 i2 = hn::NearestInt(hn::Mul(f2, vinv_scale));
        const VI32 i3 = hn::NearestInt(hn::Mul(f3, vinv_scale));

        const VI16 p16_0 = hn::OrderedDemote2To(di16, i0, i1);
        const VI16 p16_1 = hn::OrderedDemote2To(di16, i2, i3);
        const VI8 q8 = hn::OrderedDemote2To(di8, p16_0, p16_1);
        hn::StoreU(q8, di8, qb + i);
        if constexpr (kBias != 0) {
          // Sum demoted int8_t lanes (not pre-demotion int32_t) so non-finite A
          // values cannot overflow kBias * sum_q or diverge from qb[].
          v_sum = hn::Add(v_sum, hn::SumsOf8(q8));
        }
      }
      if constexpr (kBias != 0) {
        const int32_t sum_q = static_cast<int32_t>(hn::ReduceSum(di64, v_sum));
#if HWY_IS_DEBUG_BUILD
        int32_t stored_sum = 0;
        for (size_t i = 0; i < kBlockSize; ++i) stored_sum += qb[i];
        HWY_DASSERT(stored_sum == sum_q);
#endif
        bias_sum_row[b] = kBias * sum_q;
      }
    };

    const size_t full_blocks = kc / kBlockSize;
    for (size_t b = 0; b < full_blocks; ++b) {
      const size_t block_ofs = b * kBlockSize;
      quantize_block(ar + block_ofs, q_a_row + block_ofs, b);
    }
    const size_t rem_ofs = full_blocks * kBlockSize;
    const size_t rem_len = kc - rem_ofs;
    if (HWY_UNLIKELY(rem_len != 0)) {
      HWY_DASSERT(full_blocks + 1 == num_blocks);
      HWY_ALIGN BF16 padded[kBlockSize];
      hwy::ZeroBytes(padded, sizeof(padded));
      hwy::CopyBytes(ar + rem_ofs, padded, rem_len * sizeof(BF16));
      quantize_block(padded, q_a_row + rem_ofs, full_blocks);
    }
    return max_abs;
  }

  // HWY_NOINLINE keeps one SIMD quantization body shared by serial and all
  // Parallelism modes instead of duplicating across DispatchParallelism.
  template <typename TB>
  static HWY_NOINLINE HWY_ATTR void QuantizeARow(const StridedViewBF A,
                                                 const MMArgs& args,
                                                 MMQuantA& qa, size_t r) {
    using Traits = Block4Traits<TB>;
    static constexpr size_t kBlockSize = Traits::kBlockSize;
    const size_t M = args.M;
    const size_t num_kc = args.ranges_kc.NumTasks();
    const BF16* HWY_RESTRICT ar = A.Row(r);
    int8_t* HWY_RESTRICT q_row = qa.q_a.data() + r * qa.q_a_stride;
    int32_t* HWY_RESTRICT b_row = nullptr;
    if constexpr (Traits::kBias != 0) {
      b_row = qa.bias_sum_a.data() + r * qa.bias_stride;
    }
    for (size_t ikc = 0; ikc < num_kc; ++ikc) {
      const IndexRange range_kc = args.ranges_kc.Range(ikc);
      const size_t col0 = range_kc.begin();
      const size_t kc = range_kc.Num();
      HWY_DASSERT(col0 % kBlockSize == 0);
      const size_t num_blocks = hwy::DivCeil(kc, kBlockSize);
      int32_t* HWY_RESTRICT b_slice = nullptr;
      if constexpr (Traits::kBias != 0) {
        b_slice = b_row + col0 / kBlockSize;
      }
      const float max_abs = QuantizeActivationRow<Traits::kBias>(
          ar + col0, kc, num_blocks, q_row + col0, b_slice);
      float sa;
      if constexpr (Traits::kPostScale != 1.0f) {
        // Multiply by kPostScale before / 127 when safe so tiny BF16 inputs
        // (e.g. 2^-126) avoid subnormal rounding/FTZ. For huge inputs
        // (> 1e30), store negative sa to defer kPostScale in finish_row so
        // max_abs * kPostScale cannot overflow to +Inf (0 * Inf = NaN).
        if (HWY_UNLIKELY(max_abs > 1e30f)) {
          sa = -(max_abs / 127.0f);
        } else {
          sa = (max_abs * Traits::kPostScale) / 127.0f;
        }
      } else {
        sa = max_abs / 127.0f;
      }
      qa.scale_a[ikc * M + r] = sa;
    }
  }

  template <bool kSubtractBias, class DI32, class DF4, class VAcc>
  static HWY_INLINE HWY_ATTR hn::Vec<DF4> TransposeReduce4(
      const DI32 di32, const DF4 df4, const VAcc acc0, const VAcc acc1,
      const VAcc acc2, const VAcc acc3, const int32_t bias_sum) {
    // Interleave at 32-bit granularity and sum in VAcc's lane type (int16_t
    // for pre-VNNI 256-bit x86, int32_t elsewhere) to yield (0, 2, 1, 3) order.
    const hn::Repartition<hn::TFromV<VAcc>, DI32> d_acc;
    auto add_interleaved = [&](const VAcc x, const VAcc y) HWY_ATTR {
      const auto x32 = hn::BitCast(di32, x);
      const auto y32 = hn::BitCast(di32, y);
      return hn::Add(hn::BitCast(d_acc, hn::InterleaveLower(di32, x32, y32)),
                     hn::BitCast(d_acc, hn::InterleaveUpper(di32, x32, y32)));
    };
    const VAcc ab_sum = add_interleaved(acc0, acc1);
    const VAcc cd_sum = add_interleaved(acc2, acc3);
    const VAcc acbd_raw = add_interleaved(ab_sum, cd_sum);
    hn::Vec<DI32> acbd_sum;
    if constexpr (hwy::IsSame<hn::TFromV<VAcc>, int16_t>()) {
      acbd_sum = hn::WidenMulPairwiseAdd(di32, acbd_raw, hn::Set(d_acc, 1));
    } else {
      acbd_sum = acbd_raw;
    }
    if constexpr (hn::MaxLanes(di32) == 8) {
      const hn::Half<DI32> di32_4;
      auto sum4 = hn::Add(hn::LowerHalf(di32_4, acbd_sum),
                          hn::UpperHalf(di32_4, acbd_sum));
      if constexpr (kSubtractBias) {
        sum4 = hn::Sub(sum4, hn::Set(di32_4, bias_sum));
      }
      return hn::ConvertTo(df4, sum4);
    } else {
      auto sum4 = acbd_sum;
      if constexpr (kSubtractBias) {
        sum4 = hn::Sub(sum4, hn::Set(di32, bias_sum));
      }
      return hn::ConvertTo(df4, sum4);
    }
  }

  // HWY_NOINLINE gives each strip width an isolated register-allocation scope.
  template <size_t kRowsAC, typename TB, class DU8, class DF4, class Tag,
            class CView>
  static HWY_NOINLINE HWY_ATTR void LoopKC_4BitCols(
      const MatPtrT<TB>& B, const IndexRange& range_rows,
      const IndexRange& range_kc, const IndexRange& range_nc,
      const MMArgs& args, CView C_MC_NC) {
    using Traits = Block4Traits<TB>;
    static constexpr size_t kBlockSize = Traits::kBlockSize;
    static_assert(Traits::kMaxBiasedWeight <= 127,
                  "Biased weights must fit in int8_t for BitCast");
    static_assert(8 * Traits::kMaxBiasedWeight * 128 <= 32767,
                  "2-stage int16 TransposeReduce4 must not overflow");
    static_assert(static_cast<int32_t>(kBlockSize) *
                          (Traits::kMaxBiasedWeight + Traits::kBias) * 128 <
                      (1 << 24),
                  "Block dot and bias_sum must stay exact in int32/float");
    static constexpr size_t kBlockBytes = Traits::kBlockBytes;
    const DU8 du8;
    const DF4 df4;
    static constexpr bool kWide32 = (hn::MaxLanes(du8) == 32);

    const hn::RebindToSigned<DU8> di8;
    const hn::Repartition<int32_t, DU8> di32;

    using VU8 = hn::Vec<DU8>;
    using VI8 = hn::Vec<decltype(di8)>;
    using VI32 = hn::Vec<decltype(di32)>;
    using VF4 = hn::Vec<DF4>;

    HWY_DASSERT(args.quant_a != nullptr);
    const MMQuantA& qa = *args.quant_a;
    const size_t col0 = range_kc.begin();
    const size_t num_blocks = hwy::DivCeil(range_kc.Num(), kBlockSize);
    const size_t ikc =
        (args.ranges_kc.NumTasks() == 1) ? 0 : col0 / args.ranges_kc.TaskSize();
    HWY_DASSERT(col0 == ikc * args.ranges_kc.TaskSize());
    HWY_DASSERT(num_blocks <= kMaxKC / kBlockSize);
    HWY_DASSERT(range_nc.Num() % kNR == 0);
    HWY_DASSERT(col0 % kBlockSize == 0 && B.Stride() % kBlockSize == 0);

    const size_t row0 = range_rows.begin();
    const size_t mc_end = (kRowsAC == kMaxMR) ? range_rows.Num() : kRowsAC;
    HWY_DASSERT(range_rows.Num() == mc_end && mc_end % kRowsAC == 0);
    const size_t blk0 = col0 / kBlockSize;
    const size_t b_row_bytes = (B.Stride() / kBlockSize) * kBlockBytes;
    const uint8_t* HWY_RESTRICT b_col0 =
        reinterpret_cast<const uint8_t*>(B.PaddedSpan().ptr) +
        blk0 * kBlockBytes;
    const size_t qa_stride = qa.q_a_stride;
    HWY_MAYBE_UNUSED const size_t bs_stride = qa.bias_stride;
    const int8_t* HWY_RESTRICT qa_tile =
        qa.q_a.data() + row0 * qa_stride + col0;
    const int32_t* HWY_RESTRICT bs_tile = nullptr;
    if constexpr (Traits::kBias != 0) {
      bs_tile = qa.bias_sum_a.data() + row0 * bs_stride + blk0;
    }
    const float* HWY_RESTRICT sa_tile = qa.scale_a.data() + ikc * qa.M + row0;
    const float scale = args.scale_A * B.Scale();
    const float* HWY_RESTRICT add = args.add;
    const size_t nc_begin = range_nc.begin();
    const size_t nc_num = range_nc.Num();

    const VU8 mask_0f = hn::Set(du8, 0x0F);
    const auto unpack_const = Traits::UnpackConst(du8);

    // Outer inc keeps kNR packed rows of B resident in L1 across all mc strips.
    for (size_t inc = 0; inc < nc_num; inc += kNR) {
      const size_t row_b = nc_begin + inc;
      const CView C_MC_NR = C_MC_NC.View(0, inc, kNR);
      const float* HWY_RESTRICT add_row = add ? add + row_b : nullptr;
      const uint8_t* HWY_RESTRICT ptr_b0 = b_col0 + row_b * b_row_bytes;
      const uint8_t* HWY_RESTRICT ptr_b1 = ptr_b0 + b_row_bytes;
      const uint8_t* HWY_RESTRICT ptr_b2 = ptr_b0 + 2 * b_row_bytes;
      const uint8_t* HWY_RESTRICT ptr_b3 = ptr_b0 + 3 * b_row_bytes;

      for (size_t imc = 0; imc < mc_end; imc += kRowsAC) {
        const int8_t* HWY_RESTRICT qa_base = qa_tile + imc * qa_stride;
        HWY_MAYBE_UNUSED const int32_t* HWY_RESTRICT bs_base = nullptr;
        if constexpr (Traits::kBias != 0) {
          bs_base = bs_tile + imc * bs_stride;
        }
        const float* HWY_RESTRICT scale_a_ptr = sa_tile + imc;

        VF4 sum0 = hn::Zero(df4);
        VF4 sum1 = hn::Zero(df4);
        VF4 sum2 = hn::Zero(df4);
        VF4 sum3 = hn::Zero(df4);

        // Zero rows have zeroed q_a and bias_sum_a, so skipping them only in
        // finish_row keeps the inner block loop branch-free and frees 4 XMM
        // regs.
        for (size_t b = 0; b < num_blocks; ++b) {
          hwy::Prefetch(ptr_b0 + (b + 4) * kBlockBytes);
          hwy::Prefetch(ptr_b1 + (b + 4) * kBlockBytes);
          hwy::Prefetch(ptr_b2 + (b + 4) * kBlockBytes);
          hwy::Prefetch(ptr_b3 + (b + 4) * kBlockBytes);

          const uint8_t* blk0 = ptr_b0 + b * kBlockBytes;
          const uint8_t* blk1 = ptr_b1 + b * kBlockBytes;
          const uint8_t* blk2 = ptr_b2 + b * kBlockBytes;
          const uint8_t* blk3 = ptr_b3 + b * kBlockBytes;

          const VF4 v_sb = Traits::LoadScales4(df4, blk0, blk1, blk2, blk3);

          if constexpr (kWide32) {
            const VU8 b0 =
                Traits::UnpackBlock32(blk0, du8, mask_0f, unpack_const);
            const VU8 b1 =
                Traits::UnpackBlock32(blk1, du8, mask_0f, unpack_const);
            const VU8 b2 =
                Traits::UnpackBlock32(blk2, du8, mask_0f, unpack_const);
            const VU8 b3 =
                Traits::UnpackBlock32(blk3, du8, mask_0f, unpack_const);

            auto accumulate_row = [&](size_t r, VF4& sum_r) HWY_ATTR {
              const VI8 a =
                  hn::Load(di8, qa_base + r * qa_stride + b * kBlockSize);
              const auto acc0 = Dot4Bit32(di32, b0, a);
              const auto acc1 = Dot4Bit32(di32, b1, a);
              const auto acc2 = Dot4Bit32(di32, b2, a);
              const auto acc3 = Dot4Bit32(di32, b3, a);

              int32_t bias_sum = 0;
              if constexpr (Traits::kBias != 0) {
                bias_sum = bs_base[r * bs_stride + b];
              }
              const VF4 dot_f = TransposeReduce4<Traits::kBias != 0>(
                  di32, df4, acc0, acc1, acc2, acc3, bias_sum);
              sum_r = hn::MulAdd(dot_f, v_sb, sum_r);
            };

            accumulate_row(0, sum0);
            if constexpr (kRowsAC > 1) accumulate_row(1, sum1);
            if constexpr (kRowsAC > 2) accumulate_row(2, sum2);
            if constexpr (kRowsAC > 3) accumulate_row(3, sum3);
          } else {
            VU8 b0_low, b0_high;
            VU8 b1_low, b1_high;
            VU8 b2_low, b2_high;
            VU8 b3_low, b3_high;
            Traits::UnpackBlock16(blk0, du8, mask_0f, unpack_const, b0_low,
                                  b0_high);
            Traits::UnpackBlock16(blk1, du8, mask_0f, unpack_const, b1_low,
                                  b1_high);
            Traits::UnpackBlock16(blk2, du8, mask_0f, unpack_const, b2_low,
                                  b2_high);
            Traits::UnpackBlock16(blk3, du8, mask_0f, unpack_const, b3_low,
                                  b3_high);

            auto accumulate_row = [&](size_t r, VF4& sum_r) HWY_ATTR {
              const int8_t* HWY_RESTRICT qa_r = qa_base + r * qa_stride;
              const VI8 a_low = hn::Load(di8, qa_r + b * kBlockSize);
              const VI8 a_high =
                  hn::Load(di8, qa_r + b * kBlockSize + kBlockSize / 2);

              const VI32 acc0 =
                  Dot4Bit16x2(di32, b0_low, b0_high, a_low, a_high);
              const VI32 acc1 =
                  Dot4Bit16x2(di32, b1_low, b1_high, a_low, a_high);
              const VI32 acc2 =
                  Dot4Bit16x2(di32, b2_low, b2_high, a_low, a_high);
              const VI32 acc3 =
                  Dot4Bit16x2(di32, b3_low, b3_high, a_low, a_high);

              int32_t bias_sum = 0;
              if constexpr (Traits::kBias != 0) {
                bias_sum = bs_base[r * bs_stride + b];
              }
              const VF4 dot_f = TransposeReduce4<Traits::kBias != 0>(
                  di32, df4, acc0, acc1, acc2, acc3, bias_sum);
              sum_r = hn::MulAdd(dot_f, v_sb, sum_r);
            };

            accumulate_row(0, sum0);
            if constexpr (kRowsAC > 1) accumulate_row(1, sum1);
            if constexpr (kRowsAC > 2) accumulate_row(2, sum2);
            if constexpr (kRowsAC > 3) accumulate_row(3, sum3);
          }
        }

        auto finish_row = [&](size_t r, VF4 s) HWY_ATTR {
          const float sa = scale_a_ptr[r];
          if (HWY_UNLIKELY(sa == 0.0f)) return hn::Zero(df4);
          VF4 s_scaled = hn::Mul(s, hn::Set(df4, sa));
          if constexpr (Traits::kPostScale != 1.0f) {
            // Negative sa encodes a deferred kPostScale multiply
            // (max_abs > 1e30).
            if (HWY_UNLIKELY(sa < 0.0f)) {
              s_scaled = hn::Mul(s_scaled, hn::Set(df4, -Traits::kPostScale));
            }
          }
          // Reorder (0, 2, 1, 3) from TransposeReduce4 to (0, 1, 2, 3).
          return hn::Per4LaneBlockShuffle<3, 1, 2, 0>(s_scaled);
        };

        sum0 = finish_row(0, sum0);
        if constexpr (kRowsAC > 1) sum1 = finish_row(1, sum1);
        if constexpr (kRowsAC > 2) sum2 = finish_row(2, sum2);
        if constexpr (kRowsAC > 3) sum3 = finish_row(3, sum3);

        MMStoreHorizontalSumsIntoC<kRowsAC> horz;
        horz.Store(df4, sum0, sum1, sum2, sum3, scale, add_row, imc, Tag(),
                   C_MC_NR);
      }
    }
  }

  // HWY_NOINLINE keeps the 4-bit path off B3A2C0's 50 KiB B_storage frame.
  template <typename TB, typename Tag, class CView>
  static HWY_NOINLINE HWY_ATTR void B3A2C0_4Bit(const MatPtrT<TB>& B,
                                                const IndexRange& range_mc,
                                                const IndexRange& range_kc,
                                                const IndexRange& range_nc,
                                                const MMArgs& args, Tag,
                                                CView C_MC_NC) {
    static_assert(kMaxMR == 4);
    const size_t mc = range_mc.Num();
    const size_t mc_full = (mc / kMaxMR) * kMaxMR;

    auto dispatch_mc = [&](auto du8, auto df4) HWY_ATTR {
      using DU8 = decltype(du8);
      using DF4 = decltype(df4);
      auto run_tail = [&](const IndexRange& nc, CView C_view) HWY_ATTR {
        const IndexRange tail_rows(range_mc.begin() + mc_full, range_mc.end());
        CView C_tail = C_view.View(mc_full, 0, nc.Num());
        switch (mc - mc_full) {
          case 1:
            LoopKC_4BitCols<1, TB, DU8, DF4, Tag>(B, tail_rows, range_kc, nc,
                                                  args, C_tail);
            break;
          case 2:
            LoopKC_4BitCols<2, TB, DU8, DF4, Tag>(B, tail_rows, range_kc, nc,
                                                  args, C_tail);
            break;
          case 3:
            LoopKC_4BitCols<3, TB, DU8, DF4, Tag>(B, tail_rows, range_kc, nc,
                                                  args, C_tail);
            break;
          default:
            HWY_UNREACHABLE;
        }
      };
      if (mc == mc_full) {
        LoopKC_4BitCols<kMaxMR, TB, DU8, DF4, Tag>(B, range_mc, range_kc,
                                                   range_nc, args, C_MC_NC);
        return;
      }
      if (mc_full == 0) {
        run_tail(range_nc, C_MC_NC);
        return;
      }
      // Both full 4-row strips and a 1..3-row tail exist: tile range_nc into
      // L1-resident kNR-multiple chunks so B stays in L1 across both calls.
      const IndexRange full_rows(range_mc.begin(), range_mc.begin() + mc_full);
      const size_t l1_bytes = args.env.ctx.cache_info.L1Bytes()
                                  ? args.env.ctx.cache_info.L1Bytes()
                                  : size_t{32768};
      const size_t b_slice_bytes =
          hwy::DivCeil(range_kc.Num(), TB::kBlockSize) * TB::kBlockBytes;
      const size_t nc_chunk = HWY_MAX(
          kNR, hwy::RoundDownTo(
                   (l1_bytes / 2) / HWY_MAX(size_t{1}, b_slice_bytes), kNR));
      const size_t nc_num = range_nc.Num();
      for (size_t inc = 0; inc < nc_num; inc += nc_chunk) {
        const size_t chunk = HWY_MIN(nc_chunk, nc_num - inc);
        const IndexRange sub_nc(range_nc.begin() + inc,
                                range_nc.begin() + inc + chunk);
        CView C_sub = C_MC_NC.View(0, inc, chunk);
        LoopKC_4BitCols<kMaxMR, TB, DU8, DF4, Tag>(B, full_rows, range_kc,
                                                   sub_nc, args, C_sub);
        run_tail(sub_nc, C_sub);
      }
    };

    const hn::CappedTag<uint8_t, 32> du8;
    if constexpr (hn::MaxLanes(du8) == 32) {
      using DF4 =
          hn::Rebind<float, hn::Half<hn::Repartition<int32_t, decltype(du8)>>>;
      if constexpr (HWY_HAVE_SCALABLE) {
        if (HWY_LIKELY(hn::Lanes(du8) == 32)) {
          dispatch_mc(du8, DF4());
          return;
        }
      } else {
        dispatch_mc(du8, DF4());
        return;
      }
    }
    if constexpr (HWY_HAVE_SCALABLE || hn::MaxLanes(du8) != 32) {
      dispatch_mc(hn::Full128<uint8_t>(), hn::Full128<float>());
    }
  }
};

// Miscellaneous stateless helper functions.
class MMImpl {
  // Returns existing entry for the given key or -1.
  static HWY_INLINE intptr_t IndexOfKey(MMKeys::Key key, const MMKeys& keys) {
    const hwy::Span<const uint64_t> all_keys = keys.Keys();

    const hn::ScalableTag<uint64_t> d;
    using V = hn::Vec<decltype(d)>;
    const V broadcasted = Set(d, key);
    const size_t N = hn::Lanes(d);

    size_t i = 0;
    if (all_keys.size() >= N) {
      for (; i <= all_keys.size() - N; i += N) {
        const intptr_t pos = hn::FindFirstTrue(
            d, hn::Eq(broadcasted, hn::LoadU(d, &all_keys[i])));
        if (pos >= 0) return static_cast<intptr_t>(i) + pos;
      }
    }

    const size_t remaining = all_keys.size() - i;
    if (HWY_LIKELY(remaining > 0)) {
      HWY_DASSERT(remaining < N);
      const V v = hn::LoadN(d, &all_keys[i], remaining);
      const intptr_t pos = hn::FindFirstTrue(d, hn::Eq(broadcasted, v));
      if (pos >= 0) return static_cast<intptr_t>(i) + pos;
    }

    return -1;
  }

 public:
  static MMPerKey& FindOrAddPerKey(size_t M, size_t K, size_t N, size_t num_B,
                                   size_t vector_bytes,
                                   MatMulEnv::PerCluster& per_cluster) {
    const MMKeys::Key key = MMKeys::KeyFromDims(M, K, N, num_B);
    intptr_t index = IndexOfKey(key, per_cluster.keys);
    // First time we see this shape/key.
    if (HWY_UNLIKELY(index < 0)) {
      per_cluster.keys.Append(key, vector_bytes);

      // Invalidates `MMAutoTune::Best()`.
      std::vector<MMPerKey>& per_keys = per_cluster.per_key;
      index = per_keys.size();
      per_keys.push_back(MMPerKey());
    }
    return per_cluster.per_key[index];
  }

  static void NotifyAutotuneResult(MatMulEnv& env, size_t M, size_t K, size_t N,
                                   size_t num_B, double t0,
                                   MMAutoTune<MMConfig>& tuner,
                                   const MMConfig& cfg) {
    const uint64_t t1 =
        env.have_timer_stop ? hwy::timer::Stop() : hwy::timer::Start();
    const double min_elapsed = static_cast<double>(tuner.NotifyTicks(t1 - t0)) /
                               hwy::platform::InvariantTicksPerSecond();
    const double flops = 2 * M * K * N * num_B / min_elapsed;  // * 2 for FMA
    if (HWY_UNLIKELY(env.print_measurement && tuner.ShouldPrint())) {
      fprintf(
          stderr,
          "%4zu,%4zu,%4zu,B%zu,%7.1f,%.2f ms, MR%zu,%4zu,%4zu,%5zu,%-7s,%zu\n",
          M, K, N, num_B, flops * 1E-9, min_elapsed * 1E3, cfg.MR(), cfg.MC(),
          cfg.KC(), cfg.NC(), StringFromOrder(cfg.Order()), cfg.InnerTasks());
    }
    if (HWY_UNLIKELY(env.print_best && tuner.Best())) {
      const auto ratio = [&tuner](uint64_t ticks) -> double {
        return static_cast<double>(ticks) /
               static_cast<double>(tuner.BestTicks());
      };
      const MMConfig& best = *tuner.Best();
      fprintf(
          stderr,
          "\n%4zu,%4zu,%4zu,B%zu,%7.1f,%.2f ms, MR%zu,%4zu,%4zu,%5zu,%-7s,%zu, "
          "%.2fx,%.2fx\n",
          M, K, N, num_B, flops * 1E-9, min_elapsed * 1E3, best.MR(), best.MC(),
          best.KC(), best.NC(), StringFromOrder(best.Order()),
          best.InnerTasks(), ratio(tuner.WorstMinTicks()),
          ratio(tuner.FirstConfigTicks()));
    }
  }

  static void EnsureAligned(const MatPtr& A, const size_t vector_bytes) {
    // Ensure A rows are vector-aligned. Neither `Stride` nor `IsPacked` are
    // reliable: the latter returns true for single rows, and the former may
    // match `Cols` if the width matches the padding.
    // Note that B is packed in matmul_test, but otherwise generally padded.
    HWY_ASSERT(hwy::IsAligned(A.RowBytes(0), vector_bytes));
    if (A.Rows() > 1) {
      HWY_ASSERT(hwy::IsAligned(A.RowBytes(1), vector_bytes));
    }
  }
};

// Defines several variants of the outer M/N/K loops (see `MMOrder`).
class MMLoops {
 public:
  // Called from `MatMul` from two places: either with the next autotune config,
  // or with the best config. `B2` is null unless called from `TwoMatMul`.
  template <typename TB, typename TC>
  static HWY_NOINLINE void Dispatch(const StridedViewBF A, const MatPtrT<TB>& B,
                                    const MatPtrT<TB>* B2, RowPtrs<TC> C,
                                    MMArgs& args) {
    GCPP_ZONE(args.env.ctx, args.env.ctx.Worker(args.options.cluster_idx),
              Zones::kMMDispatch);

    if constexpr (IsQ4_0Stream<TB>() || IsMxFp4Stream<TB>()) {
      if (HWY_LIKELY(MMKernel::CanUse4BitKernel(B, B2, args.ranges_kc))) {
        MMQuantA& qa = args.env.per_cluster[args.options.cluster_idx].quant_a;
        MMKernel::QuantizeA<TB>(A, args, qa);
        args.quant_a = &qa;
      }
    }

    DispatchParallelism(
        args.options.parallelism, [&](const auto& parallel) HWY_ATTR {
          DispatchOrder(args.order, [&](const auto& order) HWY_ATTR {
            Loop(order, parallel, A, B, B2, C, args);
          });
        });
  }

 private:
  // Granularity of `ForN`. B rows produce C columns, so we
  // want a multiple of the line size to prevent false sharing.
  static size_t MultipleN(size_t sizeof_TC, size_t line_bytes) {
    return HWY_MAX(kNR, line_bytes / sizeof_TC);
  }

  // Single M and K ranges, parallel N.
  template <typename TB, typename TC, class Parallel>
  static HWY_INLINE void Loop(MMOrderNT, Parallel parallel,
                              const StridedViewBF A, const MatPtrT<TB>& B,
                              const MatPtrT<TB>* B2, RowPtrs<TC> C,
                              const MMArgs& args) {
    const auto zone = args.env.ctx.profiler_zones.Get(Zones::kMMNT);
    HWY_DASSERT(args.ranges_mc.NumTasks() == 1);
    HWY_DASSERT(args.ranges_kc.NumTasks() == 1);
    const IndexRange& range_mc = args.ranges_mc.Range(0);  // whole M
    const IndexRange& range_kc = args.ranges_kc.Range(0);  // whole K

    parallel.ForN(
        args.env.ctx, args.range_n, MultipleN(sizeof(TC), args.line_bytes),
        args.inner_tasks, args.options.cluster_idx,
        [&](const IndexRange& range_nc, size_t worker) HWY_ATTR {
          MMZone mm_zone;
          mm_zone.MaybeEnter(worker, zone, args.env, &args.autotune);

          MMKernel::B3A2C0(A, B, range_mc, range_kc, range_nc, args, MMSetC(),
                           C.View(0, range_nc.begin(), range_nc.Num()));

          const StridedViewBF C2 = args.env.C_tiles.C(
              Extents2D(range_mc.Num(), range_nc.Num()), worker);

          if (B2 != nullptr) {
            MMKernel::B3A2C0(A, *B2, range_mc, range_kc, range_nc, args,
                             MMSetC(), C2);
          }

          if constexpr (IsBF16<TC>()) {
            args.options.MaybeCallFunc(C, range_mc, range_nc, C2, worker);
          }
        });
  }

  // Single M range, parallel N, sequential K. Sets C, then accumulates.
  template <typename TB, typename TC, class Parallel>
  static HWY_INLINE void Loop(MMOrderNT_K, Parallel parallel,
                              const StridedViewBF A, const MatPtrT<TB>& B,
                              const MatPtrT<TB>* B2, RowPtrs<TC> C,
                              const MMArgs& args) {
    const auto zone = args.env.ctx.profiler_zones.Get(Zones::kMMNT_K);
    HWY_DASSERT(args.ranges_mc.NumTasks() == 1);
    const IndexRange& range_mc = args.ranges_mc.Range(0);  // whole M

    parallel.ForN(args.env.ctx, args.range_n,
                  MultipleN(sizeof(TC), args.line_bytes), args.inner_tasks,
                  args.options.cluster_idx,
                  [&](const IndexRange& range_nc, size_t worker) HWY_ATTR {
                    MMZone mm_zone;
                    mm_zone.MaybeEnter(worker, zone, args.env, &args.autotune);
                    MMKernel::ForeachKC(
                        A, B, range_mc, args.ranges_kc, range_nc, args,
                        C.View(0, range_nc.begin(), range_nc.Num()));

                    const StridedViewBF C2 = args.env.C_tiles.C(
                        Extents2D(range_mc.Num(), range_nc.Num()), worker);

                    if (B2 != nullptr) {
                      MMKernel::ForeachKC(A, *B2, range_mc, args.ranges_kc,
                                          range_nc, args, C2);
                    }

                    if constexpr (IsBF16<TC>()) {
                      args.options.MaybeCallFunc(C, range_mc, range_nc, C2,
                                                 worker);
                    }
                  });
  }

  // Parallel loops over mc/nc blocks of M/range_n, single K.
  // Fills `mc x nc` sections of C.
  template <typename TB, typename TC, class Parallel>
  static HWY_INLINE void Loop(MMOrderNT_MT, Parallel parallel,
                              const StridedViewBF A, const MatPtrT<TB>& B,
                              const MatPtrT<TB>* B2, RowPtrs<TC> C,
                              const MMArgs& args) {
    const auto zone = args.env.ctx.profiler_zones.Get(Zones::kMMNT_MT);
    HWY_DASSERT(args.ranges_kc.NumTasks() == 1);
    const IndexRange& range_kc = args.ranges_kc.Range(0);  // whole K

    parallel.ForRangesMC_NC(
        args.env.ctx, args.ranges_mc, args.ranges_nc, args.options.cluster_idx,
        [&](const IndexRange& range_mc, const IndexRange& range_nc,
            size_t worker) HWY_ATTR {
          MMZone mm_zone;
          mm_zone.MaybeEnter(worker, zone, args.env, &args.autotune);
          MMKernel::B3A2C0(
              A, B, range_mc, range_kc, range_nc, args, MMSetC(),
              C.View(range_mc.begin(), range_nc.begin(), range_nc.Num()));

          const StridedViewBF C2 = args.env.C_tiles.C(
              Extents2D(range_mc.Num(), range_nc.Num()), worker);

          if (B2 != nullptr) {
            MMKernel::B3A2C0(A, *B2, range_mc, range_kc, range_nc, args,
                             MMSetC(), C2);
          }
          if constexpr (IsBF16<TC>()) {
            args.options.MaybeCallFunc(C, range_mc, range_nc, C2, worker);
          }
        });
  }

  // Parallel loops over mc/nc blocks of M/range_n, sequential K.
  // Accumulates into `mc x nc` sections of `C`.
  template <typename TB, typename TC, class Parallel>
  static HWY_INLINE void Loop(MMOrderNT_MT_K, Parallel parallel,
                              const StridedViewBF A, const MatPtrT<TB>& B,
                              const MatPtrT<TB>* B2, RowPtrs<TC> C,
                              const MMArgs& args) {
    const auto zone = args.env.ctx.profiler_zones.Get(Zones::kMMNT_MT_K);

    parallel.ForRangesMC_NC(
        args.env.ctx, args.ranges_mc, args.ranges_nc, args.options.cluster_idx,
        [&](const IndexRange& range_mc, const IndexRange& range_nc,
            size_t worker) HWY_ATTR {
          MMZone mm_zone;
          mm_zone.MaybeEnter(worker, zone, args.env, &args.autotune);
          MMKernel::ForeachKC(
              A, B, range_mc, args.ranges_kc, range_nc, args,
              C.View(range_mc.begin(), range_nc.begin(), range_nc.Num()));

          const StridedViewBF C2 = args.env.C_tiles.C(
              Extents2D(range_mc.Num(), range_nc.Num()), worker);

          if (B2 != nullptr) {
            MMKernel::ForeachKC(A, *B2, range_mc, args.ranges_kc, range_nc,
                                args, C2);
          }

          if constexpr (IsBF16<TC>()) {
            args.options.MaybeCallFunc(C, range_mc, range_nc, C2, worker);
          }
        });
  }

  // Parallel loops over mc/nc blocks of M/range_n via SFC, single K.
  template <typename TB, typename TC, class Parallel>
  static HWY_INLINE void Loop(MMOrderSFC, Parallel parallel,
                              const StridedViewBF A, const MatPtrT<TB>& B,
                              const MatPtrT<TB>* B2, RowPtrs<TC> C,
                              const MMArgs& args) {
    const auto zone = args.env.ctx.profiler_zones.Get(Zones::kMMSFC);
    HWY_DASSERT(args.ranges_kc.NumTasks() == 1);
    const IndexRange& range_kc = args.ranges_kc.Range(0);  // whole K

    parallel.ForRangesSFC(
        args.env.ctx, args.ranges_mc, args.ranges_nc, args.options.cluster_idx,
        [&](const IndexRange& range_mc, const IndexRange& range_nc,
            size_t worker) HWY_ATTR {
          MMZone mm_zone;
          mm_zone.MaybeEnter(worker, zone, args.env, &args.autotune);
          MMKernel::B3A2C0(
              A, B, range_mc, range_kc, range_nc, args, MMSetC(),
              C.View(range_mc.begin(), range_nc.begin(), range_nc.Num()));

          const StridedViewBF C2 = args.env.C_tiles.C(
              Extents2D(range_mc.Num(), range_nc.Num()), worker);

          if (B2 != nullptr) {
            MMKernel::B3A2C0(A, *B2, range_mc, range_kc, range_nc, args,
                             MMSetC(), C2);
          }
          if constexpr (IsBF16<TC>()) {
            args.options.MaybeCallFunc(C, range_mc, range_nc, C2, worker);
          }
        });
  }

  // Parallel loops over mc/nc blocks of M/range_n via SFC, sequential K.
  template <typename TB, typename TC, class Parallel>
  static HWY_INLINE void Loop(MMOrderSFC_K, Parallel parallel,
                              const StridedViewBF A, const MatPtrT<TB>& B,
                              const MatPtrT<TB>* B2, RowPtrs<TC> C,
                              const MMArgs& args) {
    const auto zone = args.env.ctx.profiler_zones.Get(Zones::kMMSFC_K);

    parallel.ForRangesSFC(
        args.env.ctx, args.ranges_mc, args.ranges_nc, args.options.cluster_idx,
        [&](const IndexRange& range_mc, const IndexRange& range_nc,
            size_t worker) HWY_ATTR {
          MMZone mm_zone;
          mm_zone.MaybeEnter(worker, zone, args.env, &args.autotune);
          MMKernel::ForeachKC(
              A, B, range_mc, args.ranges_kc, range_nc, args,
              C.View(range_mc.begin(), range_nc.begin(), range_nc.Num()));

          const StridedViewBF C2 = args.env.C_tiles.C(
              Extents2D(range_mc.Num(), range_nc.Num()), worker);

          if (B2 != nullptr) {
            MMKernel::ForeachKC(A, *B2, range_mc, args.ranges_kc, range_nc,
                                args, C2);
          }

          if constexpr (IsBF16<TC>()) {
            args.options.MaybeCallFunc(C, range_mc, range_nc, C2, worker);
          }
        });
  }
};  // MMLoops

// Computes the matrix product `A * B * scale [+ add]` and stores it in `C`.
//
// `A` is a row-major matrix with `M` rows and `B` is transposed. The latter's
// `K = B.Cols()`, which must match `A.Cols()`, is the number
// of rows in the original B. `N = C.Cols()` must be a multiple of 4. There
// are no other restrictions on shape, though performance is better when `M % 4
// == 0` or `M <= 4`.
//
// If `add` is non-null, the row-vector `add` is added to each of the `M` rows
// of `C`, which is a row-major matrix with arbitrary stride. A scale for
// `add` is not supported, so make sure its scale is 1.
//
// Must not be called concurrently with the same `env`. The first few calls
// for a given shape will try different configs. The best is recorded in `env`
// and will be used for subsequent calls with that shape.
//
// Returns the (autotuning) state for the current shape. This pointer may be
// invalidated by the next call to `MatMul`.
//
// Uses considerable stack space: at least 40 KiB per thread.
template <typename TA, typename TB, typename TC>
HWY_NOINLINE MMPerKey* MatMul(const MatPtrT<TA>& A, const MatPtrT<TB>& B,
                              const float* HWY_RESTRICT add, MatMulEnv& env,
                              MatPtrT<TC>& C, MMOptions options = MMOptions()) {
  const size_t cluster_idx = options.cluster_idx;
  HWY_DASSERT(cluster_idx < env.row_ptrs.size());
  GCPP_ZONE(env.ctx, env.ctx.Worker(cluster_idx), Zones::kMMMatMul);

  RowPtrs<TC> C_rows = GetOrSetTempRowPtrs(C, env.row_ptrs[cluster_idx]);

  const size_t M = A.Rows();
  const size_t K = A.Cols();
  const size_t N = B.Rows();
  const size_t num_B = 1;

  const CacheInfo& cache = env.ctx.cache_info;
  MMPerKey& per_key = MMImpl::FindOrAddPerKey(
      M, K, N, num_B, cache.VectorBytes(), env.per_cluster[cluster_idx]);

#if GEMMA_ONEDNN_BRGEMM
  // BRGeMM path for BF16×BF16 on Intel AMX/AVX-512.
  // Requires M,N,K >= 32 and K % 32 == 0 (AMX tile constraint).
  if constexpr (IsBF16<TA>() && IsBF16<TB>()) {
    if (M >= 32 && N >= 32 && K >= 32 && (K % 32) == 0) {
      const float scale = A.Scale() * B.Scale();
      MMAutoTune<BRGeMMConfig>& brg_tuner = per_key.brgemm_autotune;

      if (HWY_LIKELY(brg_tuner.Best())) {
        if (DoMatMul_BRGeMM(A, B, C_rows, M, K, N, scale, add,
                            *brg_tuner.Best(), env.ctx, cluster_idx)) {
          return &per_key;
        }
        // BRGeMM failed; fall through to standard matmul.
      }

      if (HWY_UNLIKELY(!brg_tuner.HasCandidates())) {
        brg_tuner.SetCandidates(BRGeMMCandidates(M, K, N));
      }

      const BRGeMMConfig& cfg = brg_tuner.NextConfig();
      const uint64_t t0 = hwy::timer::Start();
      if (DoMatMul_BRGeMM(A, B, C_rows, M, K, N, scale, add, cfg, env.ctx,
                          cluster_idx)) {
        const uint64_t t1 =
            env.have_timer_stop ? hwy::timer::Stop() : hwy::timer::Start();
        brg_tuner.NotifyTicks(t1 - t0);

        if (HWY_UNLIKELY(env.print_best && brg_tuner.Best())) {
          const BRGeMMConfig& best = *brg_tuner.Best();
          fprintf(stderr,
                  "BRGeMM best: %zux%zux%zu M_blk=%zu N_blk=%zu K_blk=%zu "
                  "batch=%zu\n",
                  M, K, N, best.M_blk, best.N_blk, best.K_blk, best.batch_size);
        }
        return &per_key;
      }
      // BRGeMM failed; fall through to standard matmul.
    }
  }  // if constexpr BF16/float
#endif  // GEMMA_ONEDNN_BRGEMM

#if GEMMA_ONEDNN_MATMUL
  // OneDNN matmul-primitive path for BF16xBF16 via the threadpool runtime.
  // M == 1 was showing worse performance with OneDNN.
  if constexpr (IsBF16<TA>() && IsBF16<TB>()) {
    // NOMUTANTS(LCR): Fast-path cache skip; on CPUs without BF16 JIT,
    // re-probing oneDNN returns the same kNotSupported result at higher cost.
    if (M > 1 && per_key.onednn_status != OneDnnStatus::kNotSupported) {
      const float scale = A.Scale() * B.Scale();
      const OneDnnStatus status = DoMatMul_OneDnn(A, B, C_rows, M, K, N, scale,
                                                  add, env, cluster_idx);
      if (status == OneDnnStatus::kSupported) {
        per_key.onednn_status = OneDnnStatus::kSupported;
        return &per_key;
      }
      if (status == OneDnnStatus::kNotSupported) {
        per_key.onednn_status = OneDnnStatus::kNotSupported;
      }
      // oneDNN path failed/declined; fall through to standard matmul.
    }
  }
#endif  // GEMMA_ONEDNN_MATMUL

  // (Also auto-tunes, hence outside the timed section to prevent interference.)
  const StridedViewBF A_view =
      MMDecompress::MaybeDecompressA(A, per_key.autotune_par_a, env, options);

  MatPtrT<TB>* B2 = nullptr;  // required for type matching

  MMAutoTune<MMConfig>& tuner = per_key.autotune;
  if (HWY_LIKELY(tuner.Best())) {
    MMArgs args(env, M, K, N, A.Scale(), add, options, tuner, *tuner.Best());
    MMLoops::Dispatch(A_view, B, B2, C_rows, args);
    return &per_key;
  }

  // Autotuning, first call: enumerate all feasible configs.
  if (HWY_UNLIKELY(!tuner.HasCandidates())) {
    // Ensure matrix dimensions match each other (off the hot path).
    HWY_ASSERT(K == B.Cols());
    HWY_ASSERT(M <= kMaxBatchSize);
    HWY_ASSERT(K <= MMEntireA::kMaxK);
    HWY_ASSERT(N % kNR == 0);
    MMImpl::EnsureAligned(A, cache.VectorBytes());
    tuner.SetCandidates(
        MMCandidates(cache, M, K, N, num_B, sizeof(TC), env.print_config));
  }

  const MMConfig& cfg = tuner.NextConfig();
  MMArgs args(env, M, K, N, A.Scale(), add, options, tuner, cfg);

  const uint64_t t0 = hwy::timer::Start();
  MMLoops::Dispatch(A_view, B, B2, C_rows, args);
  MMImpl::NotifyAutotuneResult(env, M, K, N, num_B, t0, tuner, cfg);

  return &per_key;
}

// Performs A*B1 and A*B2 in parallel. This is useful for gated FFNs.
// Differences vs MatMul: The second result matrix is not materialized, it is
// only passed to the `options.func` callback. There is no `add` argument
// because it is not required for this use case. There is no default `options`
// argument because `options.func` must be set by the caller.
template <typename TB>
HWY_NOINLINE MMPerKey* TwoMatMul(const MatPtrT<BF16>& A, const MatPtrT<TB>& B1,
                                 const MatPtrT<TB>& B2, MatMulEnv& env,
                                 MatPtrT<BF16>& C, MMOptions options) {
  const size_t cluster_idx = options.cluster_idx;
  HWY_DASSERT(cluster_idx < env.row_ptrs.size());
  GCPP_ZONE(env.ctx, env.ctx.Worker(cluster_idx), Zones::kMMTwoMatMul);

  HWY_DASSERT(options.func != nullptr);  // no other way to get access to C2.

  RowPtrs<BF16> C_rows = GetOrSetTempRowPtrs(C, env.row_ptrs[cluster_idx]);

  const size_t M = A.Rows();
  const size_t K = A.Cols();
  const size_t N = B1.Rows();
  const size_t num_B = 2;

  const CacheInfo& cache = env.ctx.cache_info;
  MMPerKey& per_key = MMImpl::FindOrAddPerKey(
      M, K, N, num_B, cache.VectorBytes(), env.per_cluster[cluster_idx]);

  // (Also auto-tunes, hence outside the timed section to prevent interference.)
  const StridedViewBF A_view(A, 0, 0, A.Cols());

  MMAutoTune<MMConfig>& tuner = per_key.autotune;
  if (HWY_LIKELY(tuner.Best())) {
    // Only A scale - B1/B2 may differ, and are passed separately.
    MMArgs args(env, M, K, N, A.Scale(), /*add=*/nullptr, options, tuner,
                *tuner.Best());
    MMLoops::Dispatch(A_view, B1, &B2, C_rows, args);
    return &per_key;
  }

  // Autotuning, first call: enumerate all feasible configs.
  if (HWY_UNLIKELY(!tuner.HasCandidates())) {
    // Ensure matrix dimensions match each other (off the hot path).
    HWY_ASSERT(K == B1.Cols());
    HWY_ASSERT(K == B2.Cols());
    HWY_ASSERT(M <= kMaxBatchSize);
    HWY_ASSERT(K <= MMEntireA::kMaxK);
    HWY_ASSERT(N % kNR == 0);
    MMImpl::EnsureAligned(A, cache.VectorBytes());
    const size_t max_M = MMKeys::BucketM(M);
    tuner.SetCandidates(MMCandidates(cache, max_M, K, N, num_B, sizeof(BF16),
                                     env.print_config));
  }

  const MMConfig& cfg = tuner.NextConfig();
  // Only A scale - B1/B2 may differ, and are passed separately.
  MMArgs args(env, M, K, N, A.Scale(), /*add=*/nullptr, options, tuner, cfg);

  const uint64_t t0 = hwy::timer::Start();
  MMLoops::Dispatch(A_view, B1, &B2, C_rows, args);
  MMImpl::NotifyAutotuneResult(env, M, K, N, num_B, t0, tuner, cfg);

  return &per_key;
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#endif  // NOLINT
