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

#ifndef THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_OPTS_H_
#define THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_OPTS_H_

namespace gcpp {

// Selects alternative kernels for int8 matrix accumulation flash attention on
// AArch64 (`HWY_ARCH_ARM_A64`; ignored on other architectures unless overridden
// in tests). All options are off by default.
//
// Transitional rollout toggles pending production A/B evaluation and baseline
// replacement; exposed as process-wide options rather than kernel arguments to
// avoid threading temporary knobs through public attention signatures.
struct ArmInt8FlashAttentionOpts {
  // Computes QK for whole 32-token tiles, and the maximum logits along the way.
  // Bit-exact for finite inputs.
  bool qk_tile32 = false;

  // For blocks inside one KV chunk, steps through V by a fixed tile stride and
  // prefetches the next tiles. Bit-exact for finite inputs.
  bool sv_contiguous = false;
};

// Thread-safe process-wide options backed by independent relaxed atomics. The
// kernel snapshots all fields once per call.
ArmInt8FlashAttentionOpts GetArmInt8FlashAttentionOpts();
void SetArmInt8FlashAttentionOpts(const ArmInt8FlashAttentionOpts& opts);
void SetArmInt8QkTile32(bool enabled);
void SetArmInt8SvContiguous(bool enabled);

}  // namespace gcpp

#endif  // THIRD_PARTY_GEMMA_CPP_GEMMA_FLASH_ATTENTION_ARM_OPTS_H_
