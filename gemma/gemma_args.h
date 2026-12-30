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

// Shared between various frontends.

#ifndef THIRD_PARTY_GEMMA_CPP_GEMMA_ARGS_H_
#define THIRD_PARTY_GEMMA_CPP_GEMMA_ARGS_H_

#include <stddef.h>
#include <stdio.h>

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "compression/types.h"
#include "gemma/configs.h"
#include "io/io.h"        // Path
#include "util/args.h"    // IWYU pragma: export
#include "util/basics.h"  // Tristate
#include "util/mat.h"
#include "util/threading_context.h"
#include "hwy/aligned_allocator.h"  // Span
#include "hwy/base.h"               // HWY_ABORT
#include "hwy/profiler.h"

namespace gcpp {

struct LoaderArgs : public ArgsBase<LoaderArgs> {
  LoaderArgs(int argc, char* argv[], ConsumedArgs& consumed) {
    InitAndParse(argc, argv, consumed);
  }
  LoaderArgs(const std::string& tokenizer_path,
             const std::string& weights_path) {
    Init();  // Init sets to defaults, so assignments must come after Init().
    tokenizer.path = tokenizer_path;
    weights.path = weights_path;
  };

  Path tokenizer;
  Path weights;  // weights file location
  Tristate map;
  Tristate to_bf16;
  Tristate sfp_embedding;
  Tristate wrapping;

  template <class Visitor>
  void ForEach(const Visitor& visitor) {
    visitor(tokenizer, "tokenizer", Path(),
            "Path name of tokenizer model; only required for pre-2025 format.");
    visitor(weights, "weights", Path(),
            "Path name of model weights (.sbs) file.\n  Required argument.\n");
    visitor(map, "map", Tristate::kDefault,
            "Enable memory-mapping? -1 = auto, 0 = no, 1 = yes.");
    visitor(to_bf16, "to_bf16", Tristate::kDefault,
            "Convert weights to bf16? -1 = auto, 0 = no, 1 = yes.");
    visitor(sfp_embedding, "sfp_embedding", Tristate::kDefault,
            "Compress the embedding table to SFP while loading? This halves\n"
            "  its footprint and, for models with tied input/output\n"
            "  embeddings, the bandwidth of the per-token logits MatMul,\n"
            "  in exchange for 8-bit precision on that tensor. Enabling this\n"
            "  disables automatic mapping; explicit --map=1 still wins.\n"
            "  -1 = auto (currently off), 0 = no, 1 = yes.");
    visitor(wrapping, "wrapping", Tristate::kDefault,
            "Enable prompt wrapping? Specify 0 for pre-2025 format PT models.");
  }
};

using PromptTokens = hwy::Span<const int>;

// Batches of independent queries have their own prompt, previous token,
// position in the sequence, and KVCache.
using QueriesPromptTokens = hwy::Span<const PromptTokens>;
using QueriesToken = hwy::Span<const int>;
using QueriesPos = hwy::Span<const size_t>;

// ImageTokens are represented as a matrix, where each row corresponds
// to a token for an image patch as computed by the image encoder.
using ImageTokens = MatStorageT<float>;

// StreamFunc is called with (token, probability). For prompt tokens,
// probability is 0.0f. StreamFunc should return false to stop generation and
// true to continue generation.
using StreamFunc = std::function<bool(int, float)>;
// BatchStreamFunc is called with (query_idx, pos, token, probability).
// For prompt tokens, probability is 0.0f. Generation continues if this returns
// true and stops if it returns false. Note that query_idx is absolute, not
// relative to the batch.
using BatchStreamFunc = std::function<bool(size_t, size_t, int, float)>;
// If not empty, AcceptFunc is called with token. It should return false for
// tokens you don't want to generate and true for tokens you want to generate.
using AcceptFunc = std::function<bool(int, float)>;
// If not empty, SampleFunc is called concurrently from worker thread(s) with
// query_idx (absolute index in AllQueries, not decode-batch-relative), pos,
// logits for the next token (which it may modify/overwrite), and worker. It
// returns the next generated token and its probability.
using SampleFunc = std::function<TokenAndProb(size_t, size_t, Logits, size_t)>;
// If not empty, LayersOutputFunc is called for layer outputs, specified with:
// - index of query within containing batch (if any); zero otherwise.
// - position in the tokens sequence
// - name of the data, e.g. "tokens" for token IDs
// - layer index (or -1 for global outputs)
// - pointer to the data array
// - size of the data array
using LayersOutputFunc = std::function<void(size_t, size_t, const std::string&,
                                            int, const float*, size_t)>;
// If not empty, ActivationsObserverFunc is invoked after each layer with:
// - per-query position within the tokens sequence
// - layer index (or -1 for post-norm output)
// - activations
struct Activations;
using ActivationsObserverFunc =
    std::function<void(const QueriesPos& queries_pos, int, const Activations&)>;

// RuntimeConfig holds configuration for a single generation run.
// TODO: move into InferenceArgs, use that directly.
struct RuntimeConfig {
  // If non-null, `batch_stream_token` is called for each token in the batch,
  // otherwise `stream_token`. `query_idx` is absolute, not batch-relative.
  // This is called sequentially from the main thread.
  bool StreamToken(size_t query_idx, size_t pos, int token, float prob) const {
    PROFILER_ZONE("Gen.StreamToken");
    if (batch_stream_token) {
      return batch_stream_token(query_idx, pos, token, prob);
    }
    return stream_token(token, prob);
  }

  // Limit on the number of tokens generated.
  size_t max_generated_tokens;

  // These defaults are overridden by InferenceArgs::CopyTo(*this):
  // Max tokens per batch during prefill.
  size_t prefill_tbatch_size = kMaxBatchSize;
  // Max queries per batch (one token from each) during decode.
  size_t decode_qbatch_size = 16;

  // Sampling-related parameters.
  float temperature;  // Temperature for sampling.

  size_t top_k = 1;  // Top-k for sampling.

  int verbosity;  // Controls verbosity of printed messages.

  // Which attention implementation to use.
  AttentionImpl attention_impl = AttentionImpl::kFlash;

  // Right now it only work for tiled kv cache, implementations.
  // If not set, it will be set based on the attention_impl.
  // F32 for tiled
  // BF16 for tiled bf16
  // Int8 works for both tiled and tiled bf16.
  // If you want to use type other than F32 or BF16, you might need to update
  // call upcasted.
  std::optional<Type> kv_cache_type = {};

  // Functions operating on the generated tokens.
  StreamFunc stream_token;
  BatchStreamFunc batch_stream_token;
  AcceptFunc accept_token;  // if empty, accepts all tokens.
  SampleFunc sample_func;   // if empty, uses SampleTopK.

  // Observer callbacks for intermediate data.
  LayersOutputFunc layers_output;  // if not empty, called after each layer.
  ActivationsObserverFunc activations_observer;  // if set, called per-layer.

  // Whether to use thread spinning to reduce barrier synchronization latency.
  // Mutable so we can change kDefault to kTrue/kFalse during Generate, because
  // RuntimeConfig is const there and is not passed to the Gemma ctor. This
  // default decision is likely sufficient because it is based on whether
  // threads are successfully pinned.
  mutable Tristate use_spinning = Tristate::kDefault;

  // Whether to use continuous batching.
  bool use_continuous_batching = false;

  // DeepSeek V4: greedy self-speculative decoding with the multi-token-
  // prediction block. Requires num_mtp_layers > 0 weights, a single query and
  // top_k == 1; otherwise falls back to normal decoding with a warning.
  bool use_mtp = false;
  size_t mtp_draft_horizon = 7;
  float mtp_confidence_threshold = 0.0f;

  // By default, prefill stops after the last layer that owns a KV cache:
  // trailing layers with `LayerConfig::kv_share_layer_idx >= 0` (e.g. layers
  // 15..34 of Gemma 4 2B) write no KV during prefill and their activations are
  // never read again, so skipping them is exact. Set to true to run every
  // layer anyway (debugging, or callers inspecting prefill activations).
  bool prefill_all_layers = false;

  // By default, prefill stops before the last prompt token, which the first
  // decode step then processes. Set to true for prefill-only calls that need
  // the KV cache of every prompt token (e.g. exporting the cache). Requires
  // `max_generated_tokens == 0`, `!use_continuous_batching`, and no MTP
  // decoding (whose prefill pairs each token with its successor).
  bool prefill_last_token = false;

  // Output dimension truncation for embedding models (0 = full dimension).
  size_t embed_dim = 0;

  // Max soft image tokens for Gemma 4 ViT (0 = model default; supported:
  // 70, 140, 280). Callers must size `image_tokens` to at least
  // `EffectiveMaxImageTokens`.
  size_t max_image_tokens = 0;
};

// Prompt input shared by `Generate` and `ComputeEmbedding(s)`: tokenized text
// and optional pre-computed image tokens for multimodal models.
struct PromptInput {
  PromptTokens tokens;
  const ImageTokens* image_tokens = nullptr;

  PromptInput() = default;
  PromptInput(PromptTokens tokens, const ImageTokens* image_tokens = nullptr)
      : tokens(tokens), image_tokens(image_tokens) {}
  PromptInput(const std::vector<int>& tokens,
              const ImageTokens* image_tokens = nullptr)
      : tokens(tokens), image_tokens(image_tokens) {}
  PromptInput(const std::vector<int>&&, const ImageTokens* = nullptr) = delete;
};

struct InferenceArgs : public ArgsBase<InferenceArgs> {
  InferenceArgs(int argc, char* argv[], ConsumedArgs& consumed) {
    InitAndParse(argc, argv, consumed);
  }
  InferenceArgs() { Init(); };

  bool IsInteractive() const { return prompt.empty() && prompt_file.Empty(); }

  int verbosity;

  size_t seq_len;
  size_t max_generated_tokens;

  size_t prefill_tbatch_size;
  size_t decode_qbatch_size;

  float temperature;
  size_t top_k;
  bool deterministic;
  bool multiturn;
  Path image_file;

  int port;            // Server port
  std::string model;   // Model name for API endpoints
  std::string prompt;  // Bypasses std::getline
  // For prompts longer than the Linux terminal's 4K line edit buffer.
  Path prompt_file;
  std::string eot_line;
  std::string attention_impl;
  std::string kv_cache_type;
  bool use_mtp;
  size_t mtp_draft_horizon;
  float mtp_confidence_threshold;
  size_t embed_dim;
  size_t max_image_tokens;

  template <class Visitor>
  void ForEach(const Visitor& visitor) {
    visitor(verbosity, "verbosity", 1,
            "Show verbose developer information\n    0 = only print generation "
            "output\n    1 = standard user-facing terminal ui\n    2 = show "
            "developer/debug info).\n    Default = 1.",
            1);

    visitor(seq_len, "seq_len", size_t{8192},
            "Sequence length, capped by ModelConfig.max_seq_len.");
    visitor(max_generated_tokens, "max_generated_tokens", size_t{4096},
            "Maximum number of tokens to generate.");

    visitor(prefill_tbatch_size, "prefill_tbatch", size_t{kMaxBatchSize},
            "Prefill: max tokens per batch.");
    visitor(decode_qbatch_size, "decode_qbatch", size_t{16},
            "Decode: max queries per batch.");

    visitor(temperature, "temperature", 1.0f, "Temperature for top-K", 2);
    visitor(top_k, "top_k", size_t{1}, "Number of top-K tokens to sample from",
            2);
    visitor(deterministic, "deterministic", false,
            "Make top-k sampling deterministic", 2);
    visitor(multiturn, "multiturn", false,
            "Multiturn mode\n    0 = clear KV cache after every "
            "interaction\n    1 = continue KV cache after every interaction\n  "
            "  Default : 0 (conversation "
            "resets every turn)");
    visitor(image_file, "image_file", Path(), "Image file to load.");

    // Since it is not used in the CLI version, the print_verbosity is set
    // higher than others.
    visitor(port, "port", 8080, "Server port (default: 8080)", 3);
    visitor(model, "model", std::string("gemma3-4b"),
            "Model name for API endpoints (default: gemma3-4b)", 3);

    visitor(prompt, "prompt", std::string(""),
            "Initial prompt for non-interactive mode. When specified, "
            "generates a response and exits.",
            1);
    visitor(prompt_file, "prompt_file", Path(),
            "Path to file containing the prompt for non-interactive mode. When "
            " specified, generates a response and exits.",
            1);

    visitor(
        eot_line, "eot_line", std::string(""),
        "End of turn line. "
        "When you specify this, the prompt will be all lines "
        "before the line where only the given string appears.\n    Default = "
        "When a newline is encountered, that signals the end of the turn.",
        2);
    visitor(attention_impl, "attention_impl", std::string("flash"),
            "Attention implementation (flash, flash_transposed_qs, "
            "flash_transposed_qs_bf16, flash_transposed_qs_int16, "
            "flash_transposed_qs_int8, flash_matrix_accumulation, "
            "int8_matrix_accumulation, flash_amx).",
            2);
    visitor(kv_cache_type, "kv_cache_type", std::string(""),
            "KV cache data type (f32, bf16, int8). If empty, deduced from "
            "attention_impl.",
            2);
    visitor(use_mtp, "use_mtp", false,
            "Enable DeepSeek MTP self-speculative decoding (default: false)", 2);
    visitor(mtp_draft_horizon, "mtp_draft_horizon", size_t{7},
            "Number of MTP draft tokens to speculate per step (default: 7)", 2);
    visitor(mtp_confidence_threshold, "mtp_confidence_threshold", 0.0f,
            "Minimum top-1 probability threshold to accept MTP drafts (default: 0.0)",
            2);
    visitor(embed_dim, "embed_dim", size_t{0},
            "Truncate embedding to this dimension (0 = full dimension).", 2);
    visitor(max_image_tokens, "max_image_tokens", size_t{0},
            "Max soft image tokens for Gemma 4 ViT (0 = model default; "
            "supported: 70, 140, 280).",
            2);
  }

  void CopyTo(RuntimeConfig& runtime_config) const {
    runtime_config.max_generated_tokens = max_generated_tokens;
    runtime_config.prefill_tbatch_size = prefill_tbatch_size;
    runtime_config.decode_qbatch_size = decode_qbatch_size;
    if (prefill_tbatch_size > kMaxBatchSize) {
      HWY_ABORT(
          "prefill_tbatch_size %zu > kMaxBatchSize %zu: specify a "
          "smaller value, or increase kMaxBatchSize.\n",
          prefill_tbatch_size, kMaxBatchSize);
    }
    if (decode_qbatch_size > kMaxBatchSize) {
      HWY_ABORT(
          "decode_qbatch_size %zu > kMaxBatchSize %zu: specify a "
          "smaller value, or increase kMaxBatchSize.\n",
          decode_qbatch_size, kMaxBatchSize);
    }

    runtime_config.temperature = temperature;
    runtime_config.top_k = top_k;
    runtime_config.attention_impl = GetAttentionImpl(attention_impl);
    if (!kv_cache_type.empty()) {
      if (kv_cache_type == "int8" || kv_cache_type == "i8") {
        runtime_config.kv_cache_type = Type::kInt8;
      } else if (kv_cache_type == "bf16") {
        runtime_config.kv_cache_type = Type::kBF16;
      } else if (kv_cache_type == "f32" || kv_cache_type == "float") {
        runtime_config.kv_cache_type = Type::kF32;
      } else {
        HWY_ABORT("Unknown kv_cache_type: %s\n", kv_cache_type.c_str());
      }
    }
    runtime_config.use_mtp = use_mtp;
    runtime_config.mtp_draft_horizon = mtp_draft_horizon;
    runtime_config.mtp_confidence_threshold = mtp_confidence_threshold;
    runtime_config.embed_dim = embed_dim;
    runtime_config.max_image_tokens = max_image_tokens;
  }
};

// Bundles all args required to construct a `GemmaEnv` or the equivalent.
struct GemmaArgs {
  // For callers that do not parse command line args.
  GemmaArgs(const LoaderArgs& loader,
            const ThreadingArgs& threading = ThreadingArgs(),
            const InferenceArgs& inference = InferenceArgs())
      : loader(loader), threading(threading), inference(inference) {}

  GemmaArgs(int argc, char** argv, ConsumedArgs& consumed)
      : loader(argc, argv, consumed),
        threading(argc, argv, consumed),
        inference(argc, argv, consumed) {}

  void Help() {
    fprintf(stderr,
            "To run with pre-2025 weights, specify --tokenizer and --weights.\n"
            "With the single-file weights format, specify just --weights.\n"
            "\n*Model Loading Arguments*\n");
    loader.Help();
    fprintf(stderr, "\n*Threading Arguments*\n");
    threading.Help();
    fprintf(stderr, "\n*Inference Arguments*\n");
    inference.Help();
    fprintf(stderr, "\n");
  }

  LoaderArgs loader;
  ThreadingArgs threading;
  InferenceArgs inference;
};

}  // namespace gcpp

#endif  // THIRD_PARTY_GEMMA_CPP_GEMMA_ARGS_H_
