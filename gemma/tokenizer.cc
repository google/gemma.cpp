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

#include "gemma/tokenizer.h"

#include <stdio.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "hwy/base.h"
#include "gemma/configs.h"  // PromptWrapping
#include "tokenizer/sentencepiece_tokenizer.h"

namespace gcpp {

// Set this to true to debug tokenizer tokens.
constexpr bool kShowTokenization = false;

GemmaTokenizer::GemmaTokenizer(const std::string& tokenizer_proto) {
  if (tokenizer_proto == kMockTokenizer) return;
  impl_ = CreateSentencePieceTokenizer(tokenizer_proto);
}

GemmaTokenizer::GemmaTokenizer(std::unique_ptr<Tokenizer> impl)
    : impl_(std::move(impl)) {}

// Default suffices, but they must be defined after GemmaTokenizer::Impl.
GemmaTokenizer::~GemmaTokenizer() = default;
GemmaTokenizer::GemmaTokenizer(GemmaTokenizer&& other) = default;
GemmaTokenizer& GemmaTokenizer::operator=(GemmaTokenizer&& other) = default;

std::string GemmaTokenizer::Serialize() const {
  return impl_ ? impl_->Serialize() : kMockTokenizer;
}

bool GemmaTokenizer::Encode(const std::string& input,
                            std::vector<int>* ids) const {
  if (!impl_ || !impl_->Encode(input, *ids)) return false;
  if constexpr (kShowTokenization) {
    for (int i = 0; i < static_cast<int>(ids->size()); i++) {
      fprintf(stderr, "%3d: %d\n", i, (*ids)[i]);
    }
  }
  return true;
}

// Given a sequence of ids, decodes it into a detokenized output.
bool GemmaTokenizer::Decode(const std::vector<int>& ids,
                            std::string* detokenized) const {
  return impl_ && impl_->Decode(ids, *detokenized);
}

// Negligible CPU time in the ctor body.
GemmaChatTemplate::GemmaChatTemplate(const GemmaTokenizer& tokenizer,
                                     Model model) {
  if (model == Model::GEMMA4_26B_MOE) {
    sot_user_ = {105, 2364, 107};
    sot_model_ = {105, 4368, 107, 100, 45518, 107, 101};
    eot_ = {106, 107};
  } else if (model == Model::GEMMA4_2B || model == Model::GEMMA4_2B_LM ||
             model == Model::GEMMA4_E4B || model == Model::GEMMA4_E4B_LM ||
             IsEmbeddingGemma2(model)) {
    sot_user_ = {105, 2364, 107};
    sot_model_ = {105, 4368, 107};
    eot_ = {106, 107};
  } else if (IsQwen3(model)) {
    prepend_bos_ = false;
    HWY_ASSERT(tokenizer.Encode("<|im_start|>user\n", &sot_user_));
    HWY_ASSERT(tokenizer.Encode("<|im_start|>assistant\n", &sot_model_));
    HWY_ASSERT(tokenizer.Encode("<|im_end|>\n", &eot_));
  } else {
    sot_user_.reserve(3);
    if (!tokenizer.Encode("<start_of_turn>user\n", &sot_user_)) return;
    sot_model_.reserve(3);
    HWY_ASSERT(tokenizer.Encode("<start_of_turn>model\n", &sot_model_));
    eot_.reserve(2);
    HWY_ASSERT(tokenizer.Encode("<end_of_turn>\n", &eot_));
  }

  HWY_ASSERT(tokenizer.Encode("\n", &pali_sep_));

  // Gemma 4 uses different image boundary tokens than Gemma 3.
  // Gemma 4: <|image> (255999) ... <image|> (258882)
  // Gemma 3: \n\n<start_of_image> ... <end_of_image>\n\n
  if (model == Model::EMBEDDING_GEMMA2) {
    // EmbeddingGemma 2 uses bare <|image> (255999) ... <image|> (258882)
    // without surrounding newlines.
    vlm_soi_ = {255999};
    vlm_eoi_ = {258882};
  } else if (model == Model::GEMMA4_2B || model == Model::GEMMA4_E4B) {
    // HF format: \n\n<|image><|image|>...<image|>\n\n
    // Token 108 = \n in Gemma 4 tokenizer.
    vlm_soi_ = {108, 108, 255999};  // \n\n<|image>
    vlm_eoi_ = {258882, 108, 108};  // <image|>\n\n
  } else {
    vlm_soi_.reserve(2);
    HWY_ASSERT(tokenizer.Encode("\n\n<start_of_image>", &vlm_soi_));
    vlm_eoi_.reserve(2);
    HWY_ASSERT(tokenizer.Encode("<end_of_image>\n\n", &vlm_eoi_));
  }
}

std::vector<int> GemmaChatTemplate::Apply(size_t pos,
                                          const std::vector<int>& ids) const {
  HWY_ASSERT_M(!sot_user_.empty() && !sot_model_.empty() && !eot_.empty(),
               "GemmaChatTemplate has not been initialized.");
  std::vector<int> out;
  out.reserve(eot_.size() + sot_user_.size() + ids.size() + eot_.size() +
              sot_model_.size());

  // Start with BOS, or prepend end_of_turn if this is a continuation.
  if (pos == 0) {
    if (prepend_bos_) {
      out.push_back(BOS_ID);
    }
  } else {
    out.insert(out.cend(), eot_.cbegin(), eot_.cend());
  }
  // Start of user turn, user prompt, end of turn; then start of model turn.
  out.insert(out.cend(), sot_user_.cbegin(), sot_user_.cend());
  out.insert(out.cend(), ids.cbegin(), ids.cend());
  out.insert(out.cend(), eot_.cbegin(), eot_.cend());
  out.insert(out.cend(), sot_model_.cbegin(), sot_model_.cend());
  return out;
}

std::vector<int> GemmaChatTemplate::WrapPali(const std::vector<int>& text_part,
                                             size_t image_batch_size) const {
  HWY_ASSERT_M(!pali_sep_.empty(),
               "GemmaChatTemplate has not been initialized.");
  std::vector<int> out;
  out.reserve(image_batch_size + 1 + text_part.size() + pali_sep_.size());
  out.resize(image_batch_size, 0);
  out.push_back(BOS_ID);
  out.insert(out.cend(), text_part.cbegin(), text_part.cend());
  out.insert(out.cend(), pali_sep_.cbegin(), pali_sep_.cend());
  return out;
}

std::vector<int> GemmaChatTemplate::WrapVLM(const std::vector<int>& text_part,
                                            size_t image_batch_size) const {
  HWY_ASSERT_M(!vlm_soi_.empty() && !vlm_eoi_.empty(),
               "GemmaChatTemplate has not been initialized.");
  std::vector<int> out;
  out.reserve(text_part.size() + vlm_soi_.size() + image_batch_size +
              vlm_eoi_.size());
  out.insert(out.cend(), text_part.cbegin(), text_part.cend());
  out.insert(out.cend(), vlm_soi_.cbegin(), vlm_soi_.cend());
  out.insert(out.cend(), image_batch_size, -2);
  out.insert(out.cend(), vlm_eoi_.cbegin(), vlm_eoi_.cend());
  return out;
}

// Text
std::vector<int> WrapAndTokenize(const GemmaTokenizer& tokenizer,
                                 const GemmaChatTemplate& chat_template,
                                 const PromptWrapping wrapping, size_t pos,
                                 const std::string& prompt) {
  std::vector<int> tokens;
  HWY_ASSERT(tokenizer.Encode(prompt, &tokens));

  switch (wrapping) {
    case PromptWrapping::GEMMA_IT:
    case PromptWrapping::GEMMA_VLM:
      return chat_template.Apply(pos, tokens);
    default:
      if (pos == 0) {
        tokens.insert(tokens.cbegin(), BOS_ID);
      }
      return tokens;
  }
}

// Vision
std::vector<int> WrapAndTokenize(const GemmaTokenizer& tokenizer,
                                 const GemmaChatTemplate& chat_template,
                                 const PromptWrapping wrapping, size_t pos,
                                 const std::string& prompt,
                                 size_t image_batch_size) {
  std::vector<int> text_part;
  HWY_ASSERT(tokenizer.Encode(prompt, &text_part));
  switch (wrapping) {
    case PromptWrapping::PALIGEMMA:
      HWY_ASSERT(pos == 0);
      return chat_template.WrapPali(text_part, image_batch_size);
    case PromptWrapping::GEMMA_IT:  // Gemma 4 VLM uses IT wrapping
    case PromptWrapping::GEMMA_VLM:
      return chat_template.Apply(
          pos, chat_template.WrapVLM(text_part, image_batch_size));
    default:
      HWY_ASSERT_M(false, "Current variant does not support vision prompt.");
  }
}

// Chat history
std::vector<int> WrapAndTokenize(const GemmaTokenizer& tokenizer,
                                 const GemmaChatTemplate& chat_template,
                                 const PromptWrapping wrapping, size_t pos,
                                 const std::vector<ChatTurn>& turns) {
  HWY_ASSERT(!turns.empty() && !turns[0].is_model);
  std::vector<int> out;
  for (const ChatTurn& turn : turns) {
    std::vector<int> tokens;
    if (turn.is_model) {
      HWY_ASSERT(tokenizer.Encode(turn.text, &tokens));
    } else {
      tokens = WrapAndTokenize(tokenizer, chat_template, wrapping,
                               pos + out.size(), turn.text);
    }
    out.insert(out.cend(), tokens.cbegin(), tokens.cend());
  }
  return out;
}

}  // namespace gcpp
