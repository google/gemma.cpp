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

#ifndef THIRD_PARTY_GEMMA_CPP_GEMMA_GEMMA_H_
#define THIRD_PARTY_GEMMA_CPP_GEMMA_GEMMA_H_

#include <stdint.h>
#include <stdio.h>

#include <atomic>
#include <memory>
#include <optional>
#include <vector>

// IWYU pragma: begin_exports
#include "gemma/activations.h"
#include "gemma/configs.h"
#include "gemma/gemma_args.h"
#include "gemma/kv_cache.h"
#include "gemma/model_store.h"
#include "gemma/query.h"
#include "gemma/weights.h"
#include "io/blob_store.h"
#include "io/io.h"       // Path
#include "ops/matmul.h"  // MatMulEnv
#include "paligemma/image.h"
#include "util/basics.h"  // TokenAndProb
#include "util/threading_context.h"
#include "hwy/aligned_allocator.h"  // AlignedVector
#include "hwy/timer.h"
// IWYU pragma: end_exports

namespace gcpp {

// Used for continuous batching.
class ContinuousQBatch : public QBatch {
 public:
  ContinuousQBatch(size_t max_size, AllQueries& queries);

  // Whether we should prefill the next batch, i.e. next_to_insert_ ==
  // next_to_prefill_.
  bool ShouldPrefill() const;

  // Setup the query_idx_ to point to the next group of queries to prefill.
  void SetupNextBatchForPrefill();

  // Get the next query to insert to the generate batch.
  std::optional<size_t> GetNextToInsert();

  // Collect the kv_cache from QBatch to available_kv_caches_.
  void MaybeReleaseKV(const QBatch& from);

 public:
  int next_to_prefill_ = 0;
  int next_to_insert_ = 0;
  std::vector<KVCachePtr> available_kv_caches_;
};

struct TimingInfo {
  void NotifyImageTokenStart() { image_tokens_start = hwy::platform::Now(); }

  void NotifyImageTokenDone(size_t tokens) {
    image_tokens_duration = hwy::platform::Now() - image_tokens_start;
    image_tokens = tokens;

    if (verbosity >= 1) {
      fprintf(stderr,
              "\n\n[ Timing info ] Image token generation took: %d ms (%.1f "
              "tok/sec)\n",
              static_cast<int>(image_tokens_duration * 1E3),
              image_tokens / image_tokens_duration);
    }
  }

  // be sure to populate prefill_start before calling NotifyPrefill.
  void NotifyPrefill(size_t tokens) {
    prefill_duration = hwy::platform::Now() - prefill_start;
    prefill_tokens = tokens;
    time_to_first_token = 0.0;
    tokens_generated = 0;
  }

  // be sure to populate prefill_start and generate_start before calling
  // NotifyGenerated.
  void NotifyGenerated(size_t batch_size) {
    generation_steps += 1;
    const bool is_first = (tokens_generated == 0);
    tokens_generated += batch_size;
    if (HWY_UNLIKELY(is_first)) {
      time_to_first_token = hwy::platform::Now() - prefill_start;
      if (verbosity >= 1) {
        double prefill_tok_sec =
            static_cast<double>(prefill_tokens) / prefill_duration;
        fprintf(stderr,
                "\n\n[ Timing info ] Prefill: %d ms for %zu prompt tokens "
                "(%.2f tokens / sec); Time to first token: %d ms\n",
                static_cast<int>(prefill_duration * 1E3), prefill_tokens,
                prefill_tok_sec, static_cast<int>(time_to_first_token * 1E3));
      }
    }
    if (HWY_UNLIKELY(verbosity >= 2 && tokens_generated % 1024 == 0)) {
      double gen_tok_sec = static_cast<double>(tokens_generated) /
                           (hwy::platform::Now() - generate_start);
      fprintf(stderr,
              "\n\n[ Timing info ] %zu tokens generated "
              "(avg speed %.2f tokens / sec)\n\n",
              tokens_generated, gen_tok_sec);
    }
  }

  // be sure to populate generate_start before calling NotifyGenerateDone.
  void NotifyGenerateDone() {
    generate_duration = hwy::platform::Now() - generate_start;
    if (verbosity >= 1) {
      double gen_tok_sec =
          static_cast<double>(tokens_generated) / generate_duration;
      fprintf(stderr,
              "\n[ Timing info ] Generate: %d ms for %zu tokens (%.2f tokens / "
              "sec)\n",
              static_cast<int>(generate_duration * 1E3), tokens_generated,
              gen_tok_sec);
    }
  }

  double image_tokens_start = 0.0;
  double image_tokens_duration = 0.0;
  size_t image_tokens = 0;

  double prefill_start = 0.0;
  double prefill_duration = 0.0;
  size_t prefill_tokens = 0;

  double generate_start = 0.0;
  double generate_duration = 0.0;
  size_t tokens_generated = 0;

  double time_to_first_token = 0.0;
  size_t generation_steps = 0;

  int verbosity = 0;
};

// Returns the visual soft-token budget (0 = model default; ignored for
// non-Gemma-4 ViT models). Budgets > 280 are rejected because `kMaxBatchSize`
// (4096) caps Gemma 4 ViT patches (280 * 9 = 2520 <= 4096 < 560 * 9).
inline size_t EffectiveMaxImageTokens(const ModelConfig& config,
                                      size_t max_image_tokens) {
  const size_t pool_dim = config.vit_config.pool_dim;
  HWY_ASSERT(pool_dim > 0);
  const size_t pool_area = pool_dim * pool_dim;
  const size_t default_tokens = config.vit_config.seq_len / pool_area;
  if (config.HasGemma4Vit() && max_image_tokens > 0) {
    const bool is_supported =
        max_image_tokens == default_tokens || max_image_tokens == 70 ||
        max_image_tokens == 140 || max_image_tokens == 280;
    if (!is_supported || max_image_tokens * pool_area > kMaxBatchSize) {
      HWY_ABORT(
          "Unsupported max_image_tokens %zu for Gemma 4 ViT "
          "(supported: 70, 140, 280).\n",
          max_image_tokens);
    }
    return max_image_tokens;
  }
  return default_tokens;
}

// Buffers for `Gemma::ComputeEmbeddings`, reused by subsequent calls that fit
// within their capacity. Use one per concurrent caller.
struct EmbeddingsWorkspace {
  // Capacity: prompts per group, tokens per prompt, and rows per layer.
  size_t num_queries = 0;
  size_t num_tokens = 0;
  size_t num_rows = 0;
  AttentionImpl attention_impl = AttentionImpl::kSentinel;
  std::vector<KVCache> kv_caches;
  std::unique_ptr<Activations> activations;
};

// Buffers for `Gemma::GenerateImageTokens`, reused by subsequent calls that
// fit within their capacity for the same model config. Use one per concurrent
// caller.
// (-- LINT.IfChange(vit_workspace) --)
struct VitWorkspace {
  struct State {
    size_t num_patches = 0;
    size_t max_workers = 0;
    size_t patch_area = 0;
    bool is_gemma4_vit = false;
    // Declared before `activations` (which references `vit_config` and
    // `row_ptrs`) so `activations` is destroyed first.
    ModelConfig vit_config;
    std::vector<hwy::AlignedFreeUniquePtr<uint8_t*[]>> row_ptrs;
    Activations activations;
    MatStorageT<float> image_patches;
    MatStorageT<float> pooled;

    State(const RuntimeConfig& runtime_config, const ModelConfig& vit_cfg,
          size_t patches, size_t patch_area_in, bool gemma4_vit,
          ThreadingContext& ctx)
        : num_patches(patches),
          max_workers(ctx.pools.MaxWorkers()),
          patch_area(patch_area_in),
          is_gemma4_vit(gemma4_vit),
          vit_config(vit_cfg),
          activations(runtime_config, vit_config, patches, patches, ctx,
                      row_ptrs),
          image_patches(
              "patches",
              gemma4_vit ? Extents2D(patches, patch_area_in) : Extents2D(0, 0),
              ctx.allocator, MatPadding::kOdd),
          pooled("pooled",
                 gemma4_vit && vit_cfg.pool_dim > 0
                     ? Extents2D(
                           patches / (static_cast<size_t>(vit_cfg.pool_dim) *
                                      vit_cfg.pool_dim),
                           vit_cfg.model_dim)
                     : Extents2D(0, 0),
                 ctx.allocator, MatPadding::kOdd) {
      HWY_ASSERT(patches > 0 && patches <= UINT32_MAX);
      HWY_ASSERT(vit_cfg.model_dim > 0);
      HWY_ASSERT(vit_cfg.pool_dim > 0 && vit_cfg.pool_dim <= 16);
      HWY_ASSERT(!gemma4_vit || patch_area_in > 0);
      HWY_ASSERT(!gemma4_vit ||
                 patches >= static_cast<size_t>(vit_cfg.pool_dim) *
                                vit_cfg.pool_dim);
    }
  };

  std::unique_ptr<State> state;
};
// (-- LINT.ThenChange(gemma.cc:vit_workspace) --)

// After construction, all methods are const and thread-compatible if using
// separate `ThreadingContext` and `MatMulEnv` for each concurrent `Generate`.
class Gemma {
 public:
  // Reads weights/config/tokenizer from `BlobStore` at `args.loader.weights`.
  // `ctx` is only used to read tensors and not stored. Calls to `Generate*`
  // may reference the same, or other `ThreadingContext` via `MatMulEnv`.
  Gemma(const GemmaArgs& args, ThreadingContext& ctx);

  // Deprecated prior interface for backwards compatibility.
  Gemma(const LoaderArgs& loader, const InferenceArgs& inference,
        ThreadingContext& ctx)
      : Gemma(GemmaArgs(loader, ThreadingArgs(), inference), ctx) {}

  ~Gemma();

  const ModelConfig& Config() const { return model_.Config(); }
  const GemmaTokenizer& Tokenizer() const { return model_.Tokenizer(); }
  const WeightsPtrs& Weights() const { return weights_; }
  WeightsPtrs::Mode WeightReadMode() const { return weight_read_mode_; }
  const GemmaChatTemplate& ChatTemplate() const { return chat_template_; }
  const InferenceArgs& Inference() const { return inference_; }

  void Save(const Path& weights_path, ThreadingContext& ctx) const;

  // `pos` is the position in the KV cache. Users are responsible for
  // incrementing it in the `*StreamFunc`, or setting to zero for single-turn.
  // All `Generate*` may be called concurrently if `env` and the
  // `ThreadingContext` it references are both distinct.
  void Generate(const RuntimeConfig& runtime_config, const PromptTokens& prompt,
                size_t pos, KVCache& kv_cache, MatMulEnv& env,
                TimingInfo& timing_info) const {
    Generate(runtime_config, prompt, pos, /*prefix_end=*/0, kv_cache, env,
             timing_info);
  }
  // For prefix-LM style attention, we can pass the end of the prefix.
  void Generate(const RuntimeConfig& runtime_config, const PromptTokens& prompt,
                size_t pos, size_t prefix_end, KVCache& kv_cache,
                MatMulEnv& env, TimingInfo& timing_info) const;

  void GenerateBatch(const RuntimeConfig& runtime_config,
                     AllQueries& all_queries, MatMulEnv& env,
                     TimingInfo& timing_info) const;

  // Generates image tokens via the ViT encoder. For Gemma 4 ViT, `image_tokens`
  // must hold at least `EffectiveMaxImageTokens` rows and is resized to the
  // actual pooled count. If `workspace` is non-null, ViT buffers are reused.
  void GenerateImageTokens(const RuntimeConfig& runtime_config, size_t seq_len,
                           const Image& image, ImageTokens& image_tokens,
                           MatMulEnv& env, TimingInfo& timing_info,
                           VitWorkspace* workspace = nullptr) const;

  // Computes a normalized embedding for embedding models (e.g.
  // EMBEDDING_GEMMA2_LM, EMBEDDING_GEMMA2). Supports multimodal embeddings
  // when `runtime_config.image_tokens` is set.
  void ComputeEmbedding(const PromptTokens& prompt,
                        hwy::AlignedVector<float>& embedding,
                        MatMulEnv& env) const;
  void ComputeEmbedding(const RuntimeConfig& runtime_config,
                        const PromptTokens& prompt,
                        hwy::AlignedVector<float>& embedding,
                        MatMulEnv& env) const;
  // Computes one text-only embedding per prompt (`runtime_config.image_tokens`
  // must be nullptr). Prompts may differ in length. Their
  // tokens pass through each layer together, which amortizes reading the
  // weights over all prompts.
  // Prompts are sorted by length and grouped such that each layer sees at
  // most `kMaxBatchSize` rows; shorter prompts are padded to the longest in
  // their group, and the padding does not affect the embeddings. As for
  // `ComputeEmbedding`, each prompt must have at most `kMaxBatchSize` tokens.
  // If `workspace` is non-null, its buffers are reused if large enough,
  // otherwise (re)allocated.
  void ComputeEmbeddings(const RuntimeConfig& runtime_config,
                         hwy::Span<const PromptTokens> prompts,
                         std::vector<hwy::AlignedVector<float>>& embeddings,
                         MatMulEnv& env,
                         EmbeddingsWorkspace* workspace = nullptr) const;

 private:
  BlobReader reader_;
  ModelStore model_;
  std::vector<MatOwner> mat_owners_;
  WeightsPtrs weights_;
  WeightsPtrs::Mode weight_read_mode_;
  GemmaChatTemplate chat_template_;
  InferenceArgs inference_;
  AesCtrEngine aes_ctr_engine_;
  // Monotonic per-query stream offset so repeated Generate/GenerateBatch calls
  // draw independent RNG streams unless `inference_.deterministic` is true.
  mutable std::atomic<uint64_t> next_rng_stream_{0};
};

}  // namespace gcpp

#endif  // THIRD_PARTY_GEMMA_CPP_GEMMA_GEMMA_H_
