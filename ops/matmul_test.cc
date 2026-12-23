// Copyright 2023 Google LLC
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

// End to end test of MatMul, comparing against a reference implementation.

#include "compression/types.h"
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS GEMMA_DISABLED_TARGETS
#endif  // HWY_DISABLED_TARGETS

// matmul_static is not built as a test, hence does not define MatMulStatic for
// worse-than-baseline targets (to speed up builds), so we skip them here, too.
#ifndef HWY_SKIP_NON_BEST_BASELINE
#define HWY_SKIP_NON_BEST_BASELINE
#endif  // HWY_SKIP_NON_BEST_BASELINE

#include <stddef.h>
#include <stdio.h>

#include <atomic>
#include <limits>
#include <vector>

#include "ops/matmul.h"
#if GEMMA_ONEDNN_MATMUL
#include "oneapi/dnnl/dnnl.h"
#endif  // GEMMA_ONEDNN_MATMUL
#include "util/basics.h"
#include "util/mat.h"
#include "util/threading_context.h"
#include "hwy/contrib/thread_pool/thread_pool.h"
#include "hwy/nanobenchmark.h"  // Unpredictable1

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "ops/matmul_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
// After highway.h
#include "compression/compress-inl.h"
#include "compression/test_util-inl.h"
#include "ops/dot-inl.h"
#include "ops/matmul_static.h"  // also textual

HWY_BEFORE_NAMESPACE();
namespace gcpp {
// For running TestTiny only once. Defined within HWY_ONCE.
extern int64_t first_target;

namespace HWY_NAMESPACE {
namespace hn = hwy::HWY_NAMESPACE;

// B is already transposed.
template <typename TA, typename TB, typename TC>
HWY_INLINE void MatMulSlow(const MatPtrT<TA> A, const MatPtrT<TB> B,
                           const float* HWY_RESTRICT add_row, MatMulEnv& env,
                           MatPtrT<TC>& C) {
  // TA can be any Packed except NuqStream because it uses pointer
  // arithmetic, because it is the second argument to Dot, which does not
  // support a v_ofs.
  static_assert(sizeof(TA) >= sizeof(BF16), "A matrix must be BF16/f32");
  const float scale = A.Scale() * B.Scale();

  const hn::ScalableTag<float> df;  // lane type is ignored
  const PackedSpan<const TB> b_span = B.Span();
  const IndexRange all_rows_c(0, A.Extents().rows);
  const IndexRange all_cols_c(0, C.Cols());

  NestedPools& pools = env.ctx.pools;
  hwy::ThreadPool& all_clusters = pools.AllClusters();
  const size_t multiple = env.ctx.allocator.QuantumBytes() / sizeof(TB);
  const IndexRangePartition get_col_c =
      StaticPartition(all_cols_c, all_clusters.NumWorkers(), multiple);
  ParallelForAcrossClusters(
      get_col_c.NumTasks(), env.ctx, env.ctx.pool_callers.Get(Callers::kTest),
      [&](size_t range_idx, size_t cluster_idx) HWY_ATTR {
        const IndexRange cols_c = get_col_c.Range(range_idx);
        for (size_t r : all_rows_c) {
          TC* HWY_RESTRICT C_row = C.Row(r);
          for (size_t c : cols_c) {
            const float add = add_row ? add_row[c] : 0.0f;
            const float dot =
                Dot(df, b_span, c * B.Stride(), A.Row(r), A.Cols());
            C_row[c] = hwy::ConvertScalarTo<TC>(add + scale * dot);
          }
        }
      });
}

template <typename TA, typename TB = TA, typename TC = float>
void TestMatMul(size_t rows_ac, size_t cols_a_rows_b, size_t cols_bc, bool add,
                MatMulEnv& env, int line) {
  fprintf(stderr, "TestMatMul %zu, K=%zu, %zu, add=%d, TA=%s, TB=%s, TC=%s\n",
          rows_ac, cols_a_rows_b, cols_bc, add, TypeName<TA>(), TypeName<TB>(),
          TypeName<TC>());

  env.print_config = false;  // Too verbose.
  env.print_best = true;

  const Extents2D A_extents(rows_ac, cols_a_rows_b);
  const Extents2D B_extents(cols_bc, cols_a_rows_b);  // already transposed
  const Extents2D C_extents(rows_ac, cols_bc);

  MatStorageT<TA> A(GenerateMat<TA>(A_extents, MatPadding::kOdd, env.ctx));
  // Must be packed because we call Span() on it.
  MatStorageT<TB> BT(
      GenerateTransposedMat<TB>(B_extents, MatPadding::kPacked, env.ctx));
  MatStorageT<TC> C_slow("C_slow", C_extents, env.ctx.allocator,
                         MatPadding::kOdd);
  MatStorageT<TC> C("C", C_extents, env.ctx.allocator, MatPadding::kOdd);
  MatStorageT<TC> C2("C", C_extents, env.ctx.allocator, MatPadding::kOdd);
  C.AllocateAndAttachRowPtrs(env.row_ptrs);
  C2.AllocateAndAttachRowPtrs(env.row_ptrs);

  MatStorageT<float> add_storage =
      add ? GenerateMat<float>(Extents2D(1, cols_bc), MatPadding::kPacked,
                               env.ctx)
          : MatStorageT<float>("add", Extents2D(), env.ctx.allocator,
                               MatPadding::kPacked);
  add_storage.SetScale(1.0f);
  const float* add_row = add ? add_storage.PackedScale1() : nullptr;

  MatMulSlow(A, BT, add_row, env, C_slow);
  // A few reps to get coverage of the various autotuned code paths.
  MMOptions options;
  for (size_t rep = 0; rep < 16; ++rep) {
    MMPerKey* per_key = MatMulStatic(A, BT, add_row, env, C, options);
    AssertClose(A, BT, C_slow, C, env.ctx.allocator, env.row_ptrs, line);
    // Check before TwoMatMulStatic(), which can invalidate per_key.
    const bool autotune_done = !!per_key->autotune.Best();

    // Ensure the tiled view returns the same result as C.
    if constexpr (IsBF16<TA>() && IsBF16<TC>()) {
      // The total view area should match the entire C matrix.
      std::atomic<size_t> total_view_area = 0;

      const auto fused = [&](RowPtrsBF C2_rows, IndexRange range_r,
                             IndexRange range_c, StridedViewBF C2_view,
                             size_t worker) {
        total_view_area.fetch_add(range_r.Num() * range_c.Num());
        HWY_ASSERT(range_c.Num() <= C2_view.Cols());
        HWY_ASSERT(worker < env.ctx.pools.MaxWorkers());
        for (size_t ir = 0; ir < range_r.Num(); ++ir) {
          const size_t r = range_r.begin() + ir;
          for (size_t ic = 0; ic < range_c.Num(); ++ic) {
            const size_t c = range_c.begin() + ic;
            const float expected =
                hwy::ConvertScalarTo<float>(C2_rows.Row(r)[c]);
            const float actual =
                hwy::ConvertScalarTo<float>(C2_view.Row(ir)[ic]);
            const float L1 = hwy::ScalarAbs(actual - expected);
            if (L1 > 1E-6f) {
              HWY_ABORT("%zu: ir %zu ic %zu L1 %f expected %f actual %f.",
                        worker, ir, ic, L1, expected, actual);
            }
          }
        }
      };
      options.SetFunc(fused);
      TwoMatMulStatic(A, BT, BT, env, C2, options);
      HWY_ASSERT_EQ(C.Extents().Area(), total_view_area.load());
      options.func = nullptr;  // reset for next call

      // TwoMatMulStatic() does not support adding a bias vector.
      if (!add) {
        AssertClose(A, BT, C, C2, env.ctx.allocator, env.row_ptrs, line);
      }
    }

    if (autotune_done) break;
  }
}

using F32 = float;
using SFP = SfpStream;

// Sweep all dimensions for a single input type and Highway target, to verify
// the remainder handling.
void TestTiny() {
  if (first_target == 0) first_target = HWY_TARGET;
  if (HWY_TARGET != first_target) return;

  ThreadingArgs threading_args;
  threading_args.bind = Tristate::kTrue;
  ThreadingContext ctx(threading_args);
  MatMulEnv env(ctx);
  NestedPools& pools = env.ctx.pools;

  fprintf(stderr, "TestTiny: %s %s\n", env.ctx.topology.TopologyString(),
          pools.PinString());

  pools.MaybeStartSpinning(threading_args.spin);

  for (size_t M = 1; M <= 12; ++M) {
    for (size_t K = 1; K <= 64; K *= 2) {
      for (size_t N = 4; N <= 64; N += 4) {
        TestMatMul<F32, F32, F32>(M, K, N, /*add=*/false, env, __LINE__);
        TestMatMul<BF16, F32, F32>(M, K, N, /*add=*/false, env, __LINE__);
        TestMatMul<F32, BF16, F32>(M, K, N, /*add=*/false, env, __LINE__);
        TestMatMul<BF16, BF16, F32>(M, K, N, /*add=*/false, env, __LINE__);
      }
    }
  }
  pools.MaybeStopSpinning(threading_args.spin);
}

void TestAllMatMul() {
  // Skip EMU128 (10x slower than SSE4 for SFP) and older x86.
  // Add Unpredictable1 to prevent erroneous "unreachable code" warning.
  if (hwy::Unpredictable1() == 1 &&
      (HWY_TARGET == HWY_EMU128 || HWY_TARGET == HWY_SSE4 ||
       HWY_TARGET == HWY_SSSE3 || HWY_TARGET == HWY_SSE2)) {
    return;
  }

  ThreadingArgs threading_args;
  threading_args.bind = Tristate::kTrue;

  ThreadingContext ctx(threading_args);
  MatMulEnv env(ctx);
  NestedPools& pools = env.ctx.pools;
  pools.MaybeStartSpinning(threading_args.spin);

  // Sizes seen in gemma_test 2B. Too slow for CI, enable on-demand.
  TestMatMul<F32>(1, 2048, 512, /*add=*/false, env, __LINE__);
  //  TestMatMul<F32>(1, 2048, 2048, /*add=*/false, env, __LINE__);
  //  TestMatMul<F32>(1, 2048, 16384, /*add=*/false, env, __LINE__);
  //  TestMatMul<F32>(1, 16384, 2048, /*add=*/false, env, __LINE__);
  //  TestMatMul<F32>(1, 2048, 256000, /*add=*/false, env, __LINE__);
  //  TestMatMul<F32>(5, 2048, 512, /*add=*/false, env, __LINE__);
  //  TestMatMul<F32>(5, 2048, 2048, /*add=*/false, env, __LINE__);
  //  TestMatMul<F32>(5, 2048, 16384, /*add=*/false, env, __LINE__);
  //  TestMatMul<F32>(5, 16384, 2048, /*add=*/false, env, __LINE__);

  // medium-sized square, f32 vs bf16 for A, B, C; plus add.
  TestMatMul<F32, F32, F32>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<F32, F32, BF16>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<F32, BF16, F32>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<F32, BF16, BF16>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, F32, F32>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, F32, BF16>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, BF16, F32>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, BF16, BF16>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<F32, F32, F32>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<F32, F32, BF16>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<F32, BF16, F32>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<F32, BF16, BF16>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, F32, F32>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, F32, BF16>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, BF16, F32>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, BF16, BF16>(256, 256, 256, /*add=*/true, env, __LINE__);

  TestMatMul<F32, SFP>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, SFP>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<F32, Q4_0Stream>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, Q4_0Stream>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<F32, MxFp4Stream>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream>(256, 256, 256, /*add=*/true, env, __LINE__);

#if GEMMA_ENABLE_NUQ
  using NUQ = NuqStream;
  TestMatMul<F32, NUQ>(256, 256, 256, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, NUQ>(256, 256, 256, /*add=*/true, env, __LINE__);
  TestMatMul<F32, NUQ>(31, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, NUQ>(29, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, NUQ>(4, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, NUQ>(4, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<F32, NUQ>(3, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, NUQ>(3, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, NUQ>(2, 128, 64, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, NUQ>(2, 128, 64, /*add=*/false, env, __LINE__);
  TestMatMul<F32, NUQ>(1, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, NUQ>(1, 128, 32, /*add=*/true, env, __LINE__);
#endif

  // Non-vector-multiple K.
  TestMatMul<F32, BF16>(128, 258, 128, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, BF16>(128, 258, 128, /*add=*/true, env, __LINE__);

  // Multi-kc accumulation (K > kMaxKC) exercising MMSetC + MMAddC.
  TestMatMul<BF16, MxFp4Stream, BF16>(2, kMaxKC + 256, 32, /*add=*/false, env,
                                      __LINE__);
  TestMatMul<F32, MxFp4Stream, F32>(3, kMaxKC + 96, 32, /*add=*/true, env,
                                    __LINE__);

  // minimal non-square test. kColsARowsB must be at least 2 vectors.
  TestMatMul<F32>(35, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16>(34, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, BF16>(33, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, F32>(33, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, SFP>(31, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, SFP>(29, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, Q4_0Stream>(31, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, Q4_0Stream>(29, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, MxFp4Stream>(31, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream>(29, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream, BF16>(32, 128, 32, /*add=*/false, env,
                                      __LINE__);
  TestMatMul<F32>(4, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<BF16>(4, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<F32, BF16>(4, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, F32>(4, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<F32, SFP>(4, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, SFP>(4, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<F32, Q4_0Stream>(4, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, Q4_0Stream>(4, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<F32, MxFp4Stream>(4, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream>(4, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream, BF16>(4, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<F32>(3, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16>(3, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, BF16>(3, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, F32>(3, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, SFP>(3, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, SFP>(3, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, Q4_0Stream>(3, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, Q4_0Stream>(3, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, MxFp4Stream>(3, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream>(3, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream, BF16>(3, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32>(2, 128, 64, /*add=*/true, env, __LINE__);
  TestMatMul<BF16>(2, 128, 64, /*add=*/false, env, __LINE__);
  TestMatMul<F32, BF16>(2, 128, 64, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, F32>(2, 128, 64, /*add=*/false, env, __LINE__);
  TestMatMul<F32, SFP>(2, 128, 64, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, SFP>(2, 128, 64, /*add=*/false, env, __LINE__);
  TestMatMul<F32, Q4_0Stream>(2, 128, 64, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, Q4_0Stream>(2, 128, 64, /*add=*/false, env, __LINE__);
  TestMatMul<F32, MxFp4Stream>(2, 128, 64, /*add=*/true, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream>(2, 128, 64, /*add=*/false, env, __LINE__);
  TestMatMul<F32>(1, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16>(1, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, BF16>(1, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, F32>(1, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, SFP>(1, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, SFP>(1, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, Q4_0Stream>(1, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, Q4_0Stream>(1, 128, 32, /*add=*/true, env, __LINE__);
  TestMatMul<F32, MxFp4Stream>(1, 128, 32, /*add=*/false, env, __LINE__);
  TestMatMul<BF16, MxFp4Stream>(1, 128, 32, /*add=*/true, env, __LINE__);

  pools.MaybeStopSpinning(threading_args.spin);
}

// Verifies the direct MxFp4Stream kernel across E8M0 edge scales
// {0, 1, 127, 253, 254, 255}, all 16 E2M1 nibble values, subnormal and huge
// BF16 activations, multi-strip M = 5, and partial tail blocks (kc % 32 != 0
// with aligned stride).
void TestMxFp4EdgeCases() {
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);
  MatMulEnv env(ctx);
  env.print_config = false;
  env.print_best = false;

  const hn::ScalableTag<float> df;
  constexpr size_t kBlocks = 6;
  constexpr size_t K = kBlocks * MxFp4Stream::kBlockSize;  // 192
  constexpr size_t N = 8;

  MatStorageT<MxFp4Stream> BT("BT_edge", Extents2D(N, K), env.ctx.allocator,
                              MatPadding::kPacked);
  BT.SetScale(1.0f);
  MxFp4Stream* blocks = BT.Span().ptr;
  static constexpr uint8_t kScales[kBlocks] = {0, 1, 127, 253, 254, 255};
  for (size_t n = 0; n < N; ++n) {
    for (size_t b = 0; b < kBlocks; ++b) {
      MxFp4Stream& blk = blocks[n * kBlocks + b];
      blk.scale_e8m0 = kScales[b];
      for (size_t i = 0; i < 16; ++i) {
        if (b == 0 || b == 5) {
          // Non-zero +/-6.0 nibbles under zero/NaN scale codes must yield 0.0f.
          blk.bytes[i] = (b == 0) ? 0xF7 : 0xFF;
        } else if (b == 1) {
          // +/-0.5 * 2^-126 = +/-2^-127 (FP32 subnormal).
          blk.bytes[i] = static_cast<uint8_t>(((i + n) & 1) ? 0x19 : 0x91);
        } else if (b == 2) {
          // Exhaustively cover all 16 E2M1 nibbles (0..15).
          const uint8_t lo = static_cast<uint8_t>((i + n) & 0xF);
          const uint8_t hi = static_cast<uint8_t>((15 - i + n) & 0xF);
          blk.bytes[i] = static_cast<uint8_t>(lo | (hi << 4));
        } else {
          // Keep |E2M1| <= 1.5 so E2M1 * 2^127 stays finite in IEEE-754 float.
          const uint8_t lo = static_cast<uint8_t>(1 + ((i + n) % 3));
          const uint8_t hi = static_cast<uint8_t>(8 + 1 + ((i + n + 1) % 3));
          blk.bytes[i] = static_cast<uint8_t>(lo | (hi << 4));
        }
      }
    }
  }

  constexpr size_t kEdgeRows = 5;
  MatStorageT<BF16> A_full("A_edge", Extents2D(kEdgeRows, K), env.ctx.allocator,
                           MatPadding::kOdd);
  ZeroInit(A_full);
  // Row 0: 1e37f on zero/0xFF scale blocks (guards against Inf * 0 = NaN).
  for (size_t i = 0; i < 32; ++i) {
    A_full.Row(0)[0 + i] = hwy::BF16FromF32(1e37f);
    A_full.Row(0)[160 + i] = hwy::BF16FromF32(-1e37f);
  }
  // Row 1: isolate block 1 (e8m0 == 1 subnormal 2^-127) with period-3 signs
  // (16 % 3 != 0) so lo and hi nibbles do not cancel to 0.
  for (size_t i = 0; i < 32; ++i) {
    A_full.Row(1)[32 + i] = hwy::BF16FromF32(((i % 3) == 0) ? -0.75f : 1.0f);
  }
  // Row 2: min-normal BF16 (2^-126, tiny pre-scale path) on block 4
  // (e8m0 == 254, weight scale 2^127 -> finite O(10) dot product).
  for (size_t i = 0; i < 32; ++i) {
    A_full.Row(2)[128 + i] = hwy::BF16FromF32(
        ((i % 3) == 0) ? -8.0f * 1.17549435e-38f : 6.0f * 1.17549435e-38f);
  }
  // Row 3: all 16 E2M1 nibbles on block 2 (e8m0 == 127) and 2^-12f on blocks
  // 3..4 (e8m0 == 253, 254, guarding against premature dot_f * 2^127 overflow).
  for (size_t i = 0; i < 32; ++i) {
    A_full.Row(3)[64 + i] = hwy::BF16FromF32(1.0f / 4096.0f);
    A_full.Row(3)[96 + i] = hwy::BF16FromF32(1.0f / 4096.0f);
    A_full.Row(3)[128 + i] =
        hwy::BF16FromF32((i & 1) ? -1.0f / 4096.0f : 1.0f / 2048.0f);
  }
  // Row 4 (tail strip at M = 5): min-normal BF16 on e8m0 == 254 (non-zero
  // output with scale_a > 0, contrasting Row 0's negative deferred scale_a)
  // plus e8m0 {0, 255} blocks, catching any missing `+ imc` on tail strips.
  for (size_t i = 0; i < 32; ++i) {
    A_full.Row(4)[0 + i] = hwy::BF16FromF32(1.17549435e-38f);
    A_full.Row(4)[128 + i] = hwy::BF16FromF32(
        ((i % 3) == 0) ? 7.0f * 1.17549435e-38f : -5.0f * 1.17549435e-38f);
    A_full.Row(4)[160 + i] = hwy::BF16FromF32(-1.17549435e-38f);
  }

  // Promote A_full and BT to float for exact per-(r, c) reference and L1 norm
  // so targets with BF16 FTZ do not flush Block 1's +/-2^-127 weights.
  MatStorageT<float> A_ref("A_ref", Extents2D(kEdgeRows, K), env.ctx.allocator,
                           MatPadding::kOdd);
  for (size_t r = 0; r < kEdgeRows; ++r) {
    DecompressAndZeroPad(df, A_full.PaddedSpan(), r * A_full.Stride(),
                         A_ref.Row(r), K);
  }
  MatStorageT<float> B_ref("B_ref", Extents2D(N, K), env.ctx.allocator,
                           MatPadding::kOdd);
  for (size_t c = 0; c < N; ++c) {
    DecompressAndZeroPad(df, BT.PaddedSpan(), c * K, B_ref.Row(c), K);
  }

  MatStorageT<float> bias("bias", N, env.ctx.allocator);
  for (size_t c = 0; c < N; ++c) {
    bias.Row(0)[c] = 0.125f * static_cast<float>(c + 1);
  }

  for (size_t M = 1; M <= kEdgeRows; ++M) {
    MatPtrT<BF16> A_sub("A_sub", Extents2D(M, K));
    A_sub.SetPtr(A_full.Row(0), A_full.Stride());
    for (bool use_add : {false, true}) {
      const float* add_ptr = use_add ? bias.PackedScale1() : nullptr;
      MatStorageT<float> C("C", Extents2D(M, N), env.ctx.allocator,
                           MatPadding::kOdd);
      C.AllocateAndAttachRowPtrs(env.row_ptrs);
      MMOptions options;
      for (size_t rep = 0; rep < 8; ++rep) {
        MatMulStatic(A_sub, BT, add_ptr, env, C, options);
        for (size_t r = 0; r < M; ++r) {
          for (size_t c = 0; c < N; ++c) {
            const float add_v = use_add ? add_ptr[c] : 0.0f;
            const float expected =
                add_v + Dot(df, MakeConst(BT.Span()), c * K, A_ref.Row(r), K);
            const float actual = C.Row(r)[c];
            HWY_ASSERT(hwy::ScalarIsFinite(expected));
            HWY_ASSERT(hwy::ScalarIsFinite(actual));
            if ((r == 1 || r == 2 || r == 4) && !use_add) {
              HWY_ASSERT(expected != 0.0f);
            }
            double abs_dot = 0.0;
            for (size_t k = 0; k < K; ++k) {
              abs_dot += hwy::ScalarAbs(static_cast<double>(A_ref.Row(r)[k]) *
                                        static_cast<double>(B_ref.Row(c)[k]));
            }
            const double tol = 0.01 * abs_dot +
                               (use_add ? 1e-6 * hwy::ScalarAbs(expected) : 0);
            if (hwy::ScalarAbs(static_cast<double>(actual) -
                               static_cast<double>(expected)) > tol) {
              HWY_ABORT("M=%zu add=%d r=%zu c=%zu expected=%g actual=%g", M,
                        use_add, r, c, expected, actual);
            }
          }
        }
      }
    }
  }

  // Partial tail block (K = 70, not a multiple of 32) with block-aligned
  // B.Stride() == 96 and non-zero trailing values in cols 70..95, covering
  // single-strip (M = 1..4) and multi-strip (M = 6, 8) with row 0 zeroed.
  constexpr size_t kFullK = 96;
  constexpr size_t kSubK = 70;
  MatStorageT<MxFp4Stream> BT_full = GenerateTransposedMat<MxFp4Stream>(
      Extents2D(N, kFullK), MatPadding::kPacked, env.ctx);
  MatPtrT<MxFp4Stream> BT_sub("BT_sub", Extents2D(N, kSubK));
  BT_sub.SetPtr(BT_full.Span().ptr, kFullK);
  BT_sub.SetScale(BT_full.Scale());
  static constexpr size_t kTailMs[] = {1, 2, 3, 4, 6, 8};
  for (size_t tail_M : kTailMs) {
    MatStorageT<BF16> A_tail =
        GenerateMat<BF16>(Extents2D(tail_M, kSubK), MatPadding::kOdd, env.ctx);
    hwy::ZeroBytes(A_tail.Row(0), kSubK * sizeof(BF16));
    MatStorageT<float> C_tail("C_tail", Extents2D(tail_M, N), env.ctx.allocator,
                              MatPadding::kOdd);
    C_tail.AllocateAndAttachRowPtrs(env.row_ptrs);
    MMOptions options;
    MatMulStatic(A_tail, BT_sub, /*add=*/nullptr, env, C_tail, options);
    const float scale = A_tail.Scale() * BT_sub.Scale();
    for (size_t r = 0; r < tail_M; ++r) {
      for (size_t c = 0; c < N; ++c) {
        const float expected = scale * Dot(df, MakeConst(BT_full.Span()),
                                           c * kFullK, A_tail.Row(r), kSubK);
        const float actual = C_tail.Row(r)[c];
        HWY_ASSERT(hwy::ScalarAbs(actual - expected) <=
                   0.01f * hwy::ScalarAbs(expected) + 1e-4f);
      }
    }
  }

  // Full kMaxKC (192 blocks) at e8m0 == 254 (2^127) with +6.0 E2M1 nibbles and
  // small A = 2^-34: final dot product (~3.65e32) is finite, so sum_r must not
  // overflow to +Inf inside LoopKC_4BitCols.
  {
    constexpr size_t kMaxBlocks = kMaxKC / MxFp4Stream::kBlockSize;
    MatStorageT<MxFp4Stream> BT_max("BT_maxkc", Extents2D(kNR, kMaxKC),
                                    env.ctx.allocator, MatPadding::kPacked);
    BT_max.SetScale(1.0f);
    MxFp4Stream* max_blocks = BT_max.Span().ptr;
    for (size_t n = 0; n < kNR; ++n) {
      for (size_t b = 0; b < kMaxBlocks; ++b) {
        MxFp4Stream& blk = max_blocks[n * kMaxBlocks + b];
        blk.scale_e8m0 = 254;
        for (size_t i = 0; i < 16; ++i) {
          blk.bytes[i] = 0x77;  // +6.0 in both nibbles
        }
      }
    }
    MatStorageT<BF16> A_max("A_maxkc", Extents2D(1, kMaxKC), env.ctx.allocator,
                            MatPadding::kOdd);
    constexpr double kAVal = 5.820766091346741e-11;  // 2^-34 (exact in BF16)
    const BF16 a_bf = hwy::BF16FromF32(static_cast<float>(kAVal));
    for (size_t k = 0; k < kMaxKC; ++k) {
      A_max.Row(0)[k] = a_bf;
    }
    MatStorageT<float> C_max("C_maxkc", Extents2D(1, kNR), env.ctx.allocator,
                             MatPadding::kOdd);
    C_max.AllocateAndAttachRowPtrs(env.row_ptrs);
    MMOptions options;
    const float expected = static_cast<float>(
        static_cast<double>(kMaxKC) * 6.0 * kAVal * 1.7014118346046923e38);
    for (size_t rep = 0; rep < 8; ++rep) {
      MatMulStatic(A_max, BT_max, /*add=*/nullptr, env, C_max, options);
      for (size_t c = 0; c < kNR; ++c) {
        const float actual = C_max.Row(0)[c];
        HWY_ASSERT(hwy::ScalarIsFinite(actual));
        HWY_ASSERT(hwy::ScalarAbs(actual - expected) <= 1e-4f * expected);
      }
    }
  }
}

// Verifies biased 4-bit dot products + bias_sum correction across M = 1..4 for
// +/-1.0f (+/-127), zero, and non-extremal BF16 rows, partial tail blocks
// (including tail < 16 with non-zero trailing high nibbles), and non-finite A.
template <typename TB>
void TestBlock4BiasFor(ThreadingContext& ctx) {
  MatMulEnv env(ctx);
  const hn::ScalableTag<float> df;
  constexpr size_t kBlocks = 2, kFullK = kBlocks * TB::kBlockSize;
  constexpr size_t N = 8;
  constexpr uint8_t kMax = IsQ4_0Stream<TB>() ? 15 : 7;
  constexpr uint8_t kMin = IsQ4_0Stream<TB>() ? 0 : 15;
  constexpr uint8_t kPairs[4] = {
      static_cast<uint8_t>(kMax | (kMax << 4)),
      static_cast<uint8_t>(kMin | (kMin << 4)),
      static_cast<uint8_t>(kMax | (kMin << 4)),
      static_cast<uint8_t>(kMin | (kMax << 4)),
  };
  MatStorageT<TB> BT("BT", Extents2D(N, kFullK), env.ctx.allocator,
                     MatPadding::kPacked);
  BT.SetScale(1.0f);
  const BF16 pos1 = hwy::BF16FromF32(1.0f), neg1 = hwy::BF16FromF32(-1.0f);
  uint8_t* base = reinterpret_cast<uint8_t*>(BT.Span().ptr);
  for (size_t i = 0; i < N * kBlocks; ++i) {
    uint8_t* blk = base + i * TB::kBlockBytes;
    if constexpr (IsQ4_0Stream<TB>()) {
      hwy::CopyBytes(&pos1, blk, sizeof(BF16));
    } else {
      blk[0] = 127;
    }
    for (size_t j = 0; j < 16; ++j) {
      const uint8_t mix =
          static_cast<uint8_t>(((j + i) & 15) | (((15 - j + i) & 15) << 4));
      blk[sizeof(typename TB::ScaleT) + j] =
          (i < 8) ? kPairs[(i + i / kBlocks) & 3] : mix;
    }
  }
  MatStorageT<BF16> A("A", Extents2D(4, kFullK), env.ctx.allocator,
                      MatPadding::kOdd);
  ZeroInit(A);
  for (size_t k = 0; k < kFullK; ++k) {
    A.Row(0)[k] = pos1;
    A.Row(1)[k] = neg1;
    // Row 2 stays zero. Row 3 uses exact BF16 integers with max_abs = 127 in
    // every 32-element block so q_a exercises non-extremal values outside
    // {-127, 0, +127} without quantization error even when kc = 32.
    const float r3 =
        (k % TB::kBlockSize == 0) ? 127.0f
        : (k < 16) ? (((k / 2) & 1) ? -127.0f : 127.0f)
                   : static_cast<float>((static_cast<int>(k * 29) % 253) - 126);
    A.Row(3)[k] = hwy::BF16FromF32(r3);
  }
  for (size_t K : {kFullK, size_t{50}, size_t{40}}) {
    MatPtrT<TB> BT_sub("BT_sub", Extents2D(N, K));
    BT_sub.SetPtr(BT.Span().ptr, kFullK);
    BT_sub.SetScale(1.0f);
    for (size_t M = 1; M <= 4; ++M) {
      MatPtrT<BF16> A_sub("A_sub", Extents2D(M, K));
      A_sub.SetPtr(A.Row(0), A.Stride());
      MatStorageT<float> C("C", Extents2D(M, N), env.ctx.allocator,
                           MatPadding::kOdd);
      C.AllocateAndAttachRowPtrs(env.row_ptrs);
      MMOptions options;
      for (size_t rep = 0; rep < 4; ++rep) {
        MatMulStatic(A_sub, BT_sub, /*add=*/nullptr, env, C, options);
        for (size_t r = 0; r < M; ++r) {
          for (size_t c = 0; c < N; ++c) {
            const float exp =
                Dot(df, MakeConst(BT.Span()), c * kFullK, A.Row(r), K);
            HWY_ASSERT(hwy::ScalarAbs(C.Row(r)[c] - exp) <=
                       1e-5f * hwy::ScalarAbs(exp) + 1e-5f);
          }
        }
      }
    }
  }
  // Non-finite A (including NaN followed by finite lanes, where x86 Max keeps
  // max_abs finite) must not overflow bias_sum or trip HWY_DASSERT.
  const BF16 qnan = hwy::BF16FromF32(std::numeric_limits<float>::quiet_NaN());
  const BF16 pinf = hwy::BF16FromF32(std::numeric_limits<float>::infinity());
  const BF16 ninf = hwy::BF16FromF32(-std::numeric_limits<float>::infinity());
  A.Row(0)[0] = qnan;
  A.Row(1)[kFullK - 1] = qnan;
  A.Row(2)[0] = pinf;
  A.Row(3)[33] = ninf;
  MatStorageT<float> C_nf("C_nf", Extents2D(4, N), env.ctx.allocator,
                          MatPadding::kOdd);
  C_nf.AllocateAndAttachRowPtrs(env.row_ptrs);
  MMOptions options;
  MatMulStatic(A, BT, /*add=*/nullptr, env, C_nf, options);
  if constexpr (IsQ4_0Stream<TB>()) {
    // Hoisted sa == 0.0f guard must keep zero A rows finite with +Inf scales.
    for (size_t i = 0; i < N * kBlocks; ++i) {
      hwy::CopyBytes(&pinf, base + i * TB::kBlockBytes, sizeof(BF16));
    }
    ZeroInit(A);
    MatStorageT<float> add("add", N, env.ctx.allocator);
    for (size_t c = 0; c < N; ++c) add.Row(0)[c] = static_cast<float>(c + 1);
    for (const float* add_ptr :
         {static_cast<const float*>(nullptr), add.PackedScale1()}) {
      MatMulStatic(A, BT, add_ptr, env, C_nf, options);
      for (size_t r = 0; r < 4; ++r) {
        for (size_t c = 0; c < N; ++c) {
          HWY_ASSERT_EQ(add_ptr ? add_ptr[c] : 0.0f, C_nf.Row(r)[c]);
        }
      }
    }
  }
}

// Verifies hoisted MMQuantA indexing across M > 4 on all Highway targets
// (including SSE4/EMU128 skipped by TestAllMatMul): non-zero range_mc.begin(),
// TwoMatMulStatic, multi-chunk L1 range_nc tiling, parallel QuantizeA across
// all Parallelism modes (including concurrent kWithinCluster) at M = 17,
// K = 2048, and multi-kc (K > kMaxKC) tail widths + edge scale_a on ikc > 0.
template <typename TB>
void TestBlock4HoistedLargeMFor(ThreadingContext& ctx) {
  MatMulEnv env(ctx);
  env.print_config = false;
  env.print_best = false;
  // M = 17, K = 2048 (M * K = 34816 >= 32768) exercises parallel QuantizeA
  // across all Parallelism modes, multi-chunk L1 range_nc tiling (N = 32 >
  // nc_chunk), and sweeps autotune until NT_MT/SFC splits M (begin() > 0).
  constexpr size_t M = 17, K = 2048, N = 32;
  auto A = GenerateMat<BF16>(Extents2D(M, K), MatPadding::kOdd, ctx);
  auto B1 =
      GenerateTransposedMat<TB>(Extents2D(N, K), MatPadding::kPacked, ctx);
  auto B2 =
      GenerateTransposedMat<TB>(Extents2D(N, K), MatPadding::kPacked, ctx);
  B2.SetScale(B1.Scale() * 0.5f);
  MatStorageT<BF16> C1_s("C1_s", Extents2D(M, N), ctx.allocator,
                         MatPadding::kOdd);
  MatStorageT<BF16> C2_s("C2_s", Extents2D(M, N), ctx.allocator,
                         MatPadding::kOdd);
  MatStorageT<BF16> C1("C1", Extents2D(M, N), ctx.allocator, MatPadding::kOdd);
  MatStorageT<BF16> C2("C2", Extents2D(M, N), ctx.allocator, MatPadding::kOdd);
  C1.AllocateAndAttachRowPtrs(env.row_ptrs);
  MatMulSlow(A, B1, nullptr, env, C1_s);
  MatMulSlow(A, B2, nullptr, env, C2_s);
  std::atomic<bool> saw_nonzero_mc_begin = false;
  MMOptions options;
  auto copy_c2 = [&](RowPtrsBF, IndexRange range_r, IndexRange range_c,
                     StridedViewBF c2_view, size_t) {
    if (range_r.begin() > 0) saw_nonzero_mc_begin.store(true);
    for (size_t ir = 0; ir < range_r.Num(); ++ir) {
      hwy::CopyBytes(c2_view.Row(ir),
                     C2.Row(range_r.begin() + ir) + range_c.begin(),
                     range_c.Num() * sizeof(BF16));
    }
  };
  options.SetFunc(copy_c2);
  for (size_t rep = 0; rep < 64 && !saw_nonzero_mc_begin.load(); ++rep) {
    TwoMatMulStatic(A, B1, B2, env, C1, options);
    AssertClose(A, B1, C1_s, C1, ctx.allocator, env.row_ptrs, __LINE__);
    AssertClose(A, B2, C2_s, C2, ctx.allocator, env.row_ptrs, __LINE__);
  }
  HWY_ASSERT(saw_nonzero_mc_begin.load());

  MMOptions opt_none;
  opt_none.parallelism = Parallelism::kNone;
  MatMulStatic(A, B1, nullptr, env, C1, opt_none);
  AssertClose(A, B1, C1_s, C1, ctx.allocator, env.row_ptrs, __LINE__);

  const size_t num_clusters = ctx.pools.NumClusters();
  std::vector<MatStorageT<BF16>> C_cl;
  C_cl.reserve(num_clusters);
  for (size_t c = 0; c < num_clusters; ++c) {
    C_cl.emplace_back("C_cl", Extents2D(M, N), ctx.allocator, MatPadding::kOdd);
    C_cl.back().AllocateAndAttachRowPtrs(env.row_ptrs);
  }
  ParallelForAcrossClusters(
      num_clusters, ctx, ctx.pool_callers.Get(Callers::kTest),
      [&](size_t task, size_t cluster_idx) HWY_ATTR {
        MMOptions opt_cl;
        opt_cl.parallelism = Parallelism::kWithinCluster;
        opt_cl.cluster_idx = static_cast<uint32_t>(cluster_idx);
        MatMulStatic(A, B1, nullptr, env, C_cl[task], opt_cl);
      });
  for (size_t c = 0; c < num_clusters; ++c) {
    AssertClose(A, B1, C1_s, C_cl[c], ctx.allocator, env.row_ptrs, __LINE__);
  }

  TestMatMul<BF16, TB, BF16>(6, kMaxKC + 96, 32, /*add=*/false, env, __LINE__);
  TestMatMul<F32, TB, F32>(7, kMaxKC + 96, 32, /*add=*/true, env, __LINE__);

  // Multi-ikc (K > kMaxKC) edge scale_a indexing: sa == 0 and deferred sa < 0
  // (MxFp4 max_abs > 1e30f) on ikc > 0 across full and tail strips.
  constexpr size_t kEM = 5, kEK = kMaxKC + 96, kEN = 8;
  constexpr size_t kEBlocks = kEK / TB::kBlockSize;
  MatStorageT<TB> BT_e("BT_e", Extents2D(kEN, kEK), ctx.allocator,
                       MatPadding::kPacked);
  BT_e.SetScale(1.0f);
  const BF16 pos1 = hwy::BF16FromF32(1.0f);
  uint8_t* base = reinterpret_cast<uint8_t*>(BT_e.Span().ptr);
  for (size_t c = 0; c < kEN; ++c) {
    for (size_t b = 0; b < kEBlocks; ++b) {
      uint8_t* blk = base + (c * kEBlocks + b) * TB::kBlockBytes;
      if constexpr (IsQ4_0Stream<TB>()) {
        hwy::CopyBytes(&pos1, blk, sizeof(BF16));
        hwy::FillBytes(blk + sizeof(BF16), 0x99, 16);  // +1 in both nibbles
      } else {
        // Last block uses e8m0=24 (2^-103; v_sb=2^-126 normal) on c < 4 and
        // e8m0=0 on c >= 4 to catch Inf * 0 = NaN on ikc > 0.
        blk[0] = (b + 1 == kEBlocks) ? ((c < 4) ? 24 : 0) : 127;
        hwy::FillBytes(blk + 1, 0x22, 16);  // +1.0 in both nibbles
      }
    }
  }
  MatStorageT<BF16> A_e("A_e", Extents2D(kEM, kEK), ctx.allocator,
                        MatPadding::kOdd);
  ZeroInit(A_e);
  const BF16 last_bf = hwy::BF16FromF32(IsQ4_0Stream<TB>() ? 1.0f : 1e37f);
  const BF16 r3_a0_bf = hwy::BF16FromF32(IsQ4_0Stream<TB>() ? -2.0f : -1e6f);
  for (size_t i = 0; i < TB::kBlockSize; ++i) {
    A_e.Row(0)[i] = pos1;                            // ikc=0 sa>0, ikc>0 sa==0
    A_e.Row(1)[kEK - TB::kBlockSize + i] = last_bf;  // ikc=0 sa==0, ikc>0 edge
    A_e.Row(3)[i] = r3_a0_bf;                        // ikc=0 sa>0 + ikc>0 edge
    A_e.Row(3)[kEK - TB::kBlockSize + i] = last_bf;
    A_e.Row(4)[kEK - TB::kBlockSize + i] = last_bf;  // tail strip ikc>0 edge
  }
  MatStorageT<float> C_e("C_e", Extents2D(kEM, kEN), ctx.allocator,
                         MatPadding::kOdd);
  C_e.AllocateAndAttachRowPtrs(env.row_ptrs);
  MMOptions opt_e;
  const float last_dot_nz =
      IsQ4_0Stream<TB>()
          ? 32.0f
          : (32.0f * hwy::ConvertScalarTo<float>(last_bf) * 0x1p-103f);
  const float r3_dot0 = 32.0f * hwy::ConvertScalarTo<float>(r3_a0_bf);
  for (size_t rep = 0; rep < 4; ++rep) {
    MatMulStatic(A_e, BT_e, /*add=*/nullptr, env, C_e, opt_e);
    for (size_t r = 0; r < kEM; ++r) {
      for (size_t c = 0; c < kEN; ++c) {
        const float last_dot =
            (IsQ4_0Stream<TB>() || c < 4) ? last_dot_nz : 0.0f;
        const float exp = (r == 0)   ? 32.0f
                          : (r == 2) ? 0.0f
                          : (r == 3) ? (r3_dot0 + last_dot)
                                     : last_dot;
        const float act = C_e.Row(r)[c];
        HWY_ASSERT(hwy::ScalarIsFinite(act));
        HWY_ASSERT(hwy::ScalarAbs(act - exp) <=
                   1e-4f * hwy::ScalarAbs(exp) + 1e-5f);
      }
    }
  }
}

void TestBlock4Bias() {
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);
  TestBlock4BiasFor<Q4_0Stream>(ctx);
  TestBlock4BiasFor<MxFp4Stream>(ctx);
  TestBlock4HoistedLargeMFor<Q4_0Stream>(ctx);
  TestBlock4HoistedLargeMFor<MxFp4Stream>(ctx);
}

void TestOneDnnStatusCaching() {
#if GEMMA_ONEDNN_MATMUL
  if (first_target == 0) first_target = HWY_TARGET;
  if (HWY_TARGET != first_target) return;

  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);

  constexpr size_t M = 4;
  constexpr size_t K = 64;
  constexpr size_t N = 32;
  const Extents2D A_extents(M, K);
  const Extents2D B_extents(N, K);
  const Extents2D C_extents(M, N);

  MatStorageT<BF16> A = GenerateMat<BF16>(A_extents, MatPadding::kOdd, ctx);
  MatStorageT<BF16> BT =
      GenerateTransposedMat<BF16>(B_extents, MatPadding::kPacked, ctx);
  MatStorageT<float> C_slow("C_slow", C_extents, ctx.allocator,
                            MatPadding::kOdd);

  MatMulEnv env(ctx);
  env.print_config = false;
  env.print_best = false;
  MatMulSlow(A, BT, /*add_row=*/nullptr, env, C_slow);

  // Non-strided C layouts must fall back to Highway without marking the shared
  // MMPerKey as kNotSupported:
  //  - {0, 1, 4, 3}: breaks regularity only at row m = 2.
  //  - {0, 1, 2, 4}: breaks regularity only at the last row m = M - 1.
  //  - {3, 2, 1, 0}: negative leading dimension (ldc < N).
  MatStorageT<float> C_backing("C_backing", Extents2D(M + 1, N), ctx.allocator,
                               MatPadding::kOdd);
  MatStorageT<float> C_unshuffled("C_unshuffled", C_extents, ctx.allocator,
                                  MatPadding::kOdd);
  const size_t perms[3][M] = {{0, 1, 4, 3}, {0, 1, 2, 4}, {3, 2, 1, 0}};
  MMOptions options;
  for (const auto& perm : perms) {
    MatPtrT<float> C_nonstrided("C_nonstrided", C_extents);
    uint8_t* nonstrided_ptrs[M];
    for (size_t r = 0; r < M; ++r) {
      nonstrided_ptrs[r] = reinterpret_cast<uint8_t*>(C_backing.Row(perm[r]));
    }
    C_nonstrided.AttachRowPtrs(nonstrided_ptrs);

    MMPerKey* per_key =
        MatMulStatic(A, BT, /*add=*/nullptr, env, C_nonstrided, options);
    HWY_ASSERT(per_key->onednn_status == OneDnnStatus::kUnknown);
    for (size_t r = 0; r < M; ++r) {
      hwy::CopyBytes(C_backing.Row(perm[r]), C_unshuffled.Row(r),
                     N * sizeof(float));
    }
    AssertClose(A, BT, C_slow, C_unshuffled, ctx.allocator, env.row_ptrs,
                __LINE__);
  }

  // First regularly strided call (using packed C with exact boundary ldc == N)
  // resolves kUnknown to kSupported (when BF16 JIT is available) or
  // kNotSupported (when oneDNN only offers a "ref:" fallback).
  MatStorageT<float> C_packed("C_packed", C_extents, ctx.allocator,
                              MatPadding::kPacked);
  C_packed.AllocateAndAttachRowPtrs(env.row_ptrs);
  MMPerKey* per_key =
      MatMulStatic(A, BT, /*add=*/nullptr, env, C_packed, options);
  const OneDnnStatus resolved = per_key->onednn_status;
#if HWY_ARCH_X86_64
  const dnnl_cpu_isa_t isa = dnnl_get_effective_cpu_isa();
  const bool has_bf16_jit =
      (isa & dnnl_cpu_isa_avx512_core_bf16) == dnnl_cpu_isa_avx512_core_bf16 ||
      (isa & dnnl_cpu_isa_avx2_vnni_2) == dnnl_cpu_isa_avx2_vnni_2;
  const OneDnnStatus expected =
      has_bf16_jit ? OneDnnStatus::kSupported : OneDnnStatus::kNotSupported;
  HWY_ASSERT(resolved == expected);
#else
  HWY_ASSERT(resolved != OneDnnStatus::kUnknown);
#endif
  if (resolved == OneDnnStatus::kSupported) {
    HWY_ASSERT(!env.per_cluster[0].onednn_weights.empty());
  } else {
    HWY_ASSERT(env.per_cluster[0].onednn_weights.empty());
  }
  AssertClose(A, BT, C_slow, C_packed, ctx.allocator, env.row_ptrs, __LINE__);

  // Repeated strided call (with odd padding, ldc > N) keeps the cached status.
  MatStorageT<float> C_strided("C_strided", C_extents, ctx.allocator,
                               MatPadding::kOdd);
  C_strided.AllocateAndAttachRowPtrs(env.row_ptrs);
  per_key = MatMulStatic(A, BT, /*add=*/nullptr, env, C_strided, options);
  HWY_ASSERT(per_key->onednn_status == resolved);
  AssertClose(A, BT, C_slow, C_strided, ctx.allocator, env.row_ptrs, __LINE__);

  // Non-strided C after resolution must not overwrite kSupported.
  {
    MatPtrT<float> C_nonstrided("C_nonstrided", C_extents);
    uint8_t* nonstrided_ptrs[M];
    for (size_t r = 0; r < M; ++r) {
      nonstrided_ptrs[r] = reinterpret_cast<uint8_t*>(C_backing.Row(M - 1 - r));
    }
    C_nonstrided.AttachRowPtrs(nonstrided_ptrs);
    per_key = MatMulStatic(A, BT, /*add=*/nullptr, env, C_nonstrided, options);
    HWY_ASSERT(per_key->onednn_status == resolved);
    for (size_t r = 0; r < M; ++r) {
      hwy::CopyBytes(C_backing.Row(M - 1 - r), C_unshuffled.Row(r),
                     N * sizeof(float));
    }
    AssertClose(A, BT, C_slow, C_unshuffled, ctx.allocator, env.row_ptrs,
                __LINE__);
  }

  // Short-circuit verification: once kNotSupported is cached for a key,
  // MatMul must skip DoMatMul_OneDnn entirely (even on BF16-JIT-capable CPUs).
  // M = 1 and M = 2 share BucketM == 3, so M = 1 creates the key untouched.
  MatMulEnv env_skip(ctx);
  env_skip.print_config = false;
  env_skip.print_best = false;
  MatStorageT<BF16> A1 = GenerateMat<BF16>(Extents2D(1, K), MatPadding::kOdd,
                                           ctx);
  MatStorageT<float> C1("C1", Extents2D(1, N), ctx.allocator, MatPadding::kOdd);
  C1.AllocateAndAttachRowPtrs(env_skip.row_ptrs);
  MMPerKey* key_skip =
      MatMulStatic(A1, BT, /*add=*/nullptr, env_skip, C1, options);
  HWY_ASSERT(key_skip->onednn_status == OneDnnStatus::kUnknown);
  HWY_ASSERT(env_skip.per_cluster[0].onednn_weights.empty());

  key_skip->onednn_status = OneDnnStatus::kNotSupported;

  MatStorageT<BF16> A2 = GenerateMat<BF16>(Extents2D(2, K), MatPadding::kOdd,
                                           ctx);
  MatStorageT<float> C2_slow("C2_slow", Extents2D(2, N), ctx.allocator,
                             MatPadding::kOdd);
  MatStorageT<float> C2("C2", Extents2D(2, N), ctx.allocator, MatPadding::kOdd);
  C2.AllocateAndAttachRowPtrs(env_skip.row_ptrs);
  MatMulSlow(A2, BT, /*add_row=*/nullptr, env_skip, C2_slow);

  MMPerKey* key_after =
      MatMulStatic(A2, BT, /*add=*/nullptr, env_skip, C2, options);
  HWY_ASSERT(key_after->onednn_status == OneDnnStatus::kNotSupported);
  HWY_ASSERT(env_skip.per_cluster[0].onednn_weights.empty());
  AssertClose(A2, BT, C2_slow, C2, ctx.allocator, env_skip.row_ptrs, __LINE__);
#endif  // GEMMA_ONEDNN_MATMUL
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace gcpp
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace gcpp {
int64_t first_target = 0;  // none run yet
HWY_BEFORE_TEST(MatMulTest);
HWY_EXPORT_AND_TEST_P(MatMulTest, TestTiny);
HWY_EXPORT_AND_TEST_P(MatMulTest, TestMxFp4EdgeCases);
HWY_EXPORT_AND_TEST_P(MatMulTest, TestBlock4Bias);
HWY_EXPORT_AND_TEST_P(MatMulTest, TestOneDnnStatusCaching);
HWY_EXPORT_AND_TEST_P(MatMulTest, TestAllMatMul);
HWY_AFTER_TEST();

}  // namespace gcpp

#endif
