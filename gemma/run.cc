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

// Command line text interface to gemma.

#include <stdio.h>

#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "compression/types.h"  // PromptWrapping
#include "evals/benchmark_helper.h"
#include "gemma/gemma.h"  // Gemma
#include "gemma/gemma_args.h"
#include "gemma/tokenizer.h"  // WrapAndTokenize
#include "ops/matmul.h"       // MatMulEnv
#include "paligemma/image.h"
#include "util/args.h"  // HasHelp
#include "hwy/base.h"
#include "hwy/highway.h"
#include "hwy/profiler.h"

#if (!defined(HWY_VERSION_LT) || HWY_VERSION_LT(1, 2)) && !HWY_IDE
#error "Please update to version 1.2 of github.com/google/highway."
#endif
#if HWY_CXX_LANG < 201703L
#error "Gemma.cpp requires C++17, please pass -std=c++17."
#endif

static constexpr bool kVerboseLogTokens = false;

namespace gcpp {

static constexpr std::string_view kAsciiArtBanner = R""(
  __ _  ___ _ __ ___  _ __ ___   __ _   ___ _ __  _ __
 / _` |/ _ \ '_ ` _ \| '_ ` _ \ / _` | / __| '_ \| '_ \
| (_| |  __/ | | | | | | | | | | (_| || (__| |_) | |_) |
 \__, |\___|_| |_| |_|_| |_| |_|\__,_(_)___| .__/| .__/
  __/ |                                    | |   | |
 |___/                                     |_|   |_|
)"";

std::string GetPromptFromStream(std::istream& input, int verbosity,
                                std::string_view eot_line) {
  if (verbosity >= 1) {
    std::cout << "> " << std::flush;
  }

  std::string prompt_string;
  if (eot_line.empty()) {
    std::getline(input, prompt_string);
  } else {
    std::string line;
    while (std::getline(input, line)) {
      if (line == eot_line) {
        break;
      }
      prompt_string += line + "\n";
    }
  }
  return prompt_string;
}

// Get prompt either from interactive input or command line
std::string GetPrompt(const InferenceArgs& inference) {
  // If prompt is provided via command line, use that
  if (!inference.prompt.empty()) return inference.prompt;
  if (!inference.prompt_file.Empty()) {
    PROFILER_ZONE("Gen.ReadPrompt");
    return ReadFileToString(inference.prompt_file);
  }

  PROFILER_ZONE("Gen.input");
  return GetPromptFromStream(std::cin, inference.verbosity, inference.eot_line);
}

// Returns whether the CLI should run an interactive stdin REPL loop.
// Embedding models given `--image_file` without `--prompt` run a single
// image-only embedding instead of blocking on stdin.
static bool IsInteractiveRun(const ModelConfig& config,
                             const InferenceArgs& inference) {
  return inference.IsInteractive() &&
         !(config.IsEmbedding() && !inference.image_file.path.empty());
}

// The main Read-Eval-Print Loop.
void ReplGemma(const GemmaArgs& args, const Gemma& gemma, KVCache& kv_cache,
               MatMulEnv& env) {
  PROFILER_ZONE("Gen.misc");
  const InferenceArgs& inference = args.inference;
  const int verbosity = inference.verbosity;
  size_t abs_pos = 0;                     // across turns
  size_t tokens_generated_this_turn = 0;  // differentiates prefill from reply
  size_t prompt_size = 0;
  const ModelConfig& config = gemma.Config();

  TimingInfo timing_info = {.verbosity = inference.verbosity};

  const bool have_image = !inference.image_file.path.empty();
  Image image;
  if (inference.max_image_tokens > 0 && !config.HasGemma4Vit()) {
    HWY_WARN("--max_image_tokens is only supported for Gemma 4 ViT models.");
  }
  const size_t max_image_tokens =
      have_image ? EffectiveMaxImageTokens(config, inference.max_image_tokens)
                 : 0;
  ImageTokens image_tokens(
      "image_tokens",
      have_image ? Extents2D(max_image_tokens, config.model_dim)
                 : Extents2D(0, 0),
      env.ctx.allocator, MatPadding::kOdd);
  image_tokens.AllocateAndAttachRowPtrs(env.row_ptrs);
  if (have_image) {
    HWY_ASSERT(IsVlmWrapping(config.wrapping) ||
               !config.vit_config.layer_configs.empty());
    HWY_ASSERT(image.ReadPPM(inference.image_file.path));
    // Gemma 4 ViT does its own aspect-ratio-preserving resize, so skip
    // the forced square resize for Gemma 4 VLM.
    if (!config.HasGemma4Vit()) {
      const size_t image_size = config.vit_config.image_size;
      image.Resize(image_size, image_size);
    }
    RuntimeConfig runtime_config = {
        .verbosity = verbosity,
        .use_spinning = args.threading.spin,
        .max_image_tokens = inference.max_image_tokens};
    gemma.GenerateImageTokens(runtime_config, kv_cache.SeqLen(), image,
                              image_tokens, env, timing_info);
  }

  // callback function invoked for each generated token.
  auto batch_stream_token = [&](size_t query_idx, size_t pos, int token,
                                float) {
    HWY_ASSERT(pos == abs_pos);
    ++abs_pos;

    std::string token_text;
    if (!gemma.Tokenizer().Decode(std::vector<int>{token}, &token_text)) {
      if (token == -2) return true;  // Gemma 3 ViT?
      HWY_WARN("Failed to decode token %d.", token);
    }

    const bool in_prompt = tokens_generated_this_turn < prompt_size;
    const bool first_response_token = tokens_generated_this_turn == prompt_size;
    ++tokens_generated_this_turn;
    if (in_prompt) {
      if (inference.verbosity >= 1) {
        std::cout << "." << std::flush;
      }
      return true;
    } else if (config.IsEOS(token)) {
      if (inference.verbosity >= 2) {
        std::cout << "\n[ End ]\n";
      }
      return true;
    }
    if (first_response_token) {
      token_text.erase(0, token_text.find_first_not_of(" \t\n"));
      if (inference.verbosity >= 1) {
        std::cout << "\n\n";
      }
    }
    std::cout << token_text << std::flush;
    return true;
  };

  while (true) {  // Loop until user quits.
    tokens_generated_this_turn = 0;

    const bool is_interactive = IsInteractiveRun(config, inference);
    const std::string prompt_string =
        inference.IsInteractive() && !is_interactive ? ""
                                                     : GetPrompt(inference);
    if (is_interactive) {  // handle special commands:
      if (!std::cin) return;

      // If !eot_line.empty(), we append \n, so only look at the first 2 chars.
      if (prompt_string.size() >= 2 && prompt_string[0] == '%') {
        if (prompt_string[1] == 'q' || prompt_string[1] == 'Q') return;
        if (prompt_string[1] == 'c' || prompt_string[1] == 'C') {
          abs_pos = 0;
          continue;
        }
      }

      if (prompt_string.empty()) {
        std::cout << "Use '%q' to quit.\n";
        continue;
      }
    }

    // Set up runtime config.
    RuntimeConfig runtime_config = {.verbosity = inference.verbosity,
                                    .batch_stream_token = batch_stream_token,
                                    .use_spinning = args.threading.spin};
    inference.CopyTo(runtime_config);
    std::vector<int> prompt;
    if (config.IsEmbedding()) {
      prompt.clear();
      HWY_ASSERT(gemma.Tokenizer().Encode(prompt_string, &prompt));
      if (IsEmbeddingGemma2(config.model)) {
        if (have_image) {
          prompt = gemma.ChatTemplate().WrapVLM(prompt, image_tokens.Rows());
        }
        prompt.insert(prompt.begin(), BOS_ID);
        prompt.push_back(config.eos_id);
      }
      hwy::AlignedVector<float> embedding;
      gemma.ComputeEmbedding(
          runtime_config,
          PromptInput(prompt, have_image ? &image_tokens : nullptr), embedding,
          env);
      std::cout << "[ Embedding: size " << embedding.size() << " ]\n";
      for (size_t i = 0; i < embedding.size(); ++i) {
        std::cout << embedding[i] << (i + 1 < embedding.size() ? " " : "\n");
      }
      if (!is_interactive) break;
      continue;
    }

    size_t prefix_end = 0;
    if (have_image) {
      prompt = WrapAndTokenize(gemma.Tokenizer(), gemma.ChatTemplate(),
                               config.wrapping, abs_pos, prompt_string,
                               image_tokens.Rows());
      // PrefixLM sees/attends to all tokens.
      runtime_config.prefill_tbatch_size = prompt.size();

      prompt_size = prompt.size() - image_tokens.Rows();
      if (config.wrapping == PromptWrapping::PALIGEMMA) {
        // The end of the prefix for prefix-LM style attention in Paligemma.
        // See Figure 2 of https://arxiv.org/abs/2407.07726.
        prefix_end = prompt_size;
      }
    } else {
      prompt = WrapAndTokenize(gemma.Tokenizer(), gemma.ChatTemplate(),
                               config.wrapping, abs_pos, prompt_string);
      prompt_size = prompt.size();
    }
    if (config.is_encoder_decoder) {
      // Encoder-decoder models consume the source prompt in the encoder, then
      // stream only decoder outputs.
      prompt_size = 0;
    }

    if constexpr (kVerboseLogTokens) {
      for (int i = 0; i < prompt_size; ++i) {
        fprintf(stderr, "DDD TOKEN %3d: %6d\n", i, prompt[i]);
      }
    }

    // Generate until EOS or max_generated_tokens.
    if (inference.verbosity >= 1) {
      std::cerr << "\n[ Reading prompt ] " << std::flush;
    }
    // -1 because our prefill does not generate KVs for the last token. Do not
    // just pass abs_pos - 1 because our callback checks pos == abs_pos.
    if (abs_pos > 0) --abs_pos;
    gemma.Generate(runtime_config,
                   PromptInput(prompt, have_image ? &image_tokens : nullptr),
                   abs_pos, prefix_end, kv_cache, env, timing_info);
    std::cout << "\n\n";

    // In non-interactive mode, we only process one prompt/turn.
    if (!is_interactive) break;

    // Prepare for the next turn. Works only for PaliGemma.
    if (!inference.multiturn || config.wrapping == PromptWrapping::PALIGEMMA) {
      abs_pos = 0;  // Start a new turn at position 0.
    } else {
      // The last token was either EOS, then it should be ignored because it is
      // never part of the dialog, see Table 5 in the Gemma-2 paper:
      // https://arxiv.org/pdf/2408.00118
      // Or we have hit max_generated_tokens, then the last token will be lost.
      // (We could store it in stream_token, and then prepend to the next turn,
      // but it's not worth the complexity, as multi-turn with max_generated is
      // not a common use case.)
      // In either case, we need to rewind abs_pos by one.
      HWY_ASSERT(abs_pos > 0);
      abs_pos--;
    }
  }
}

void Run(const GemmaArgs& args) {
  PROFILER_ZONE("Run.misc");

  ThreadingContext ctx(args.threading);
  MatMulEnv env(ctx);
  const InferenceArgs& inference = args.inference;
  if (inference.verbosity >= 3) env.print_best = true;
  const Gemma gemma(args, ctx);
  RuntimeConfig runtime_config;
  inference.CopyTo(runtime_config);
  KVCache kv_cache(gemma.Config(), inference, runtime_config, ctx.allocator);

  if (inference.verbosity >= 1) {
    ShowConfig(args, gemma.Config(), gemma.WeightReadMode(), ctx);

    // Skip the banner and instructions in non-interactive mode
    if (IsInteractiveRun(gemma.Config(), inference)) {
      std::string instructions =
          "*Usage*\n"
          "  Enter an instruction and press enter (%C resets conversation, "
          "%Q quits).\n";
      const std::string multiturn =
          inference.multiturn == 0
              ? std::string(
                    "  Since multiturn is set to 0, conversation will "
                    "automatically reset every turn.\n\n")
              : "\n";
      const std::string examples =
          "*Examples*\n"
          "  - Write an email to grandma thanking her for the cookies.\n"
          "  - What are some historical attractions to visit around "
          "Massachusetts?\n"
          "  - Compute the nth fibonacci number in javascript.\n"
          "  - Write a standup comedy bit about GPU programming.\n";
      instructions += multiturn;
      instructions += examples;

      std::cout << "\033[2J\033[1;1H"  // clear screen
                << kAsciiArtBanner << "\n\n";
      std::cout << "\n" << instructions << "\n";
    }
  }

  ReplGemma(args, gemma, kv_cache, env);
}

}  // namespace gcpp

int main(int argc, char** argv) {
  gcpp::InternalInit();
  int verbosity = 0;
  {
    // Negligible CPU time.
    gcpp::ConsumedArgs consumed(argc, argv);
    gcpp::GemmaArgs args(argc, argv, consumed);

    if (gcpp::HasHelp(argc, argv)) {
      std::cerr << gcpp::kAsciiArtBanner;
      fprintf(stderr,
              "\n\ngemma.cpp : a lightweight, standalone C++ inference engine\n"
              "==========================================================\n\n"
              "*Example Usage*\n\n./gemma --tokenizer tokenizer.spm "
              "--weights gemma2-2b-it-sfp.sbs\n\n");
      args.Help();
      consumed.ClearUnconsumed();
      return 0;
    }

    // After `HasHelp` so that we print --help even if unconsumed args remain.
    consumed.AbortIfUnconsumed();

    verbosity = args.inference.verbosity;
    gcpp::Run(args);
  }
  PROFILER_PRINT_RESULTS();  // Must call outside the zone above.
  return 0;
}
