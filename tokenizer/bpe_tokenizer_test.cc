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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "gemma/tokenizer.h"
#include "tokenizer/bpe_tokenizer.h"
#include "io/io.h"

namespace gcpp {
namespace {

// Tokenizer fixtures live next to the downloaded Gemma checkpoint. Tests run
// with the working directory set to the repository root.
constexpr const char* kTokenizerJson =
    "tokenizer/testdata/tokenizer.json";
constexpr const char* kTokenizerPacked =
    "tokenizer/testdata/tokenizer.packed";
constexpr const char* kTokenizerModel =
    "tokenizer/testdata/tokenizer.model";
constexpr const char* kCorpus =
    "testdata/frankenstein.txt";

std::string ReadFileOrAbort(const std::string& path) {
  return ReadFileToString(Path(path));
}

std::vector<std::string> ReadLines(const std::string& path) {
  std::string content = ReadFileToString(Path(path));
  std::vector<std::string> lines;
  std::stringstream ss(content);
  std::string line;
  while (std::getline(ss, line)) {
    lines.push_back(line);
  }
  return lines;
}

// Shares the tokenizer construction across test cases.
class BpeTokenizerTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    sp_ = new GemmaTokenizer(ReadFileOrAbort(kTokenizerModel));
    bpe_ = new GemmaTokenizer(
        CreateBpeTokenizer(ReadFileOrAbort(kTokenizerPacked)));
  }
  static void TearDownTestSuite() {
    delete sp_;
    delete bpe_;
    sp_ = nullptr;
    bpe_ = nullptr;
  }

  // Asserts the BPE encoding of `text` matches SentencePiece exactly.
  void ExpectSameIds(const std::string& text) {
    std::vector<int> sp_ids, bpe_ids;
    ASSERT_TRUE(sp_->Encode(text, &sp_ids));
    ASSERT_TRUE(bpe_->Encode(text, &bpe_ids));
    EXPECT_EQ(bpe_ids, sp_ids) << "Mismatch on: [" << text << "]";
  }

  static inline GemmaTokenizer* sp_ = nullptr;
  static inline GemmaTokenizer* bpe_ = nullptr;
};

TEST_F(BpeTokenizerTest, MatchesSentencePieceOnCorpus) {
  const std::vector<std::string> lines = ReadLines(kCorpus);
  ASSERT_FALSE(lines.empty());
  size_t total_tokens = 0;
  for (const std::string& line : lines) {
    std::vector<int> sp_ids, bpe_ids;
    ASSERT_TRUE(sp_->Encode(line, &sp_ids));
    ASSERT_TRUE(bpe_->Encode(line, &bpe_ids));
    ASSERT_EQ(bpe_ids, sp_ids) << "Mismatch on line: [" << line << "]";
    total_tokens += sp_ids.size();
  }
  EXPECT_GT(total_tokens, 0u);
}

TEST_F(BpeTokenizerTest, MatchesOnWholeFile) {
  ExpectSameIds(ReadFileOrAbort(kCorpus));
}

TEST_F(BpeTokenizerTest, EdgeCases) {
  ExpectSameIds("");
  ExpectSameIds(" ");
  ExpectSameIds("  ");
  ExpectSameIds("   leading spaces");
  ExpectSameIds("trailing spaces   ");
  ExpectSameIds("\n");
  ExpectSameIds("\t\ttabs");
  ExpectSameIds("Hello, world!");
  ExpectSameIds("multiple   internal    spaces");
  ExpectSameIds("CamelCaseAndnumbers12345");
  ExpectSameIds("punctuation?!.,;:'\"()[]{}");
}

TEST_F(BpeTokenizerTest, Unicode) {
  ExpectSameIds("café déjà vu naïve");
  ExpectSameIds("Ελληνικά κείμενο");
  ExpectSameIds("日本語のテキスト");
  ExpectSameIds("emoji 😀🎉🚀 fall back to bytes");
  ExpectSameIds("mixed 中文 and English 123");
}

TEST_F(BpeTokenizerTest, SpecialTokens) {
  ExpectSameIds("<start_of_turn>user\n");
  ExpectSameIds("<start_of_turn>model\n");
  ExpectSameIds("<end_of_turn>\n");
  ExpectSameIds("hello<end_of_turn>world");
  ExpectSameIds("\n\n<start_of_image>");
  ExpectSameIds("<end_of_image>\n\n");
}

TEST_F(BpeTokenizerTest, DecodeRoundTrip) {
  const std::vector<std::string> lines = ReadLines(kCorpus);
  ASSERT_FALSE(lines.empty());
  for (const std::string& line : lines) {
    std::vector<int> ids;
    ASSERT_TRUE(sp_->Encode(line, &ids));
    std::string bpe_text, sp_text;
    ASSERT_TRUE(bpe_->Decode(ids, &bpe_text));
    ASSERT_TRUE(sp_->Decode(ids, &sp_text));
    EXPECT_EQ(bpe_text, sp_text) << "Decode mismatch on line: [" << line << "]";
    EXPECT_EQ(bpe_text, line)
        << "Round-trip mismatch on line: [" << line << "]";
  }
}

// A tokenizer rebuilt from the compact binary should behave identically to
// the one parsed from tokenizer.json.
TEST_F(BpeTokenizerTest, CompactRoundTrip) {
  const std::string compact = bpe_->Serialize();
  EXPECT_LT(compact.size(), ReadFileOrAbort(kTokenizerJson).size());

  const GemmaTokenizer compact_bpe(CreateBpeTokenizer(compact));

  const std::vector<std::string> samples = {
      "",
      " ",
      "Hello, world!",
      "   leading spaces",
      "trailing spaces   ",
      "café déjà vu naïve",
      "日本語のテキスト",
      "emoji 😀🎉🚀 fall back to bytes",
      "<start_of_turn>user\n",
      "hello<end_of_turn>world",
      "CamelCaseAndnumbers12345",
      "punctuation?!.,;:'\"()[]{}",
  };
  for (const std::string& s : samples) {
    std::vector<int> json_ids, compact_ids;
    ASSERT_TRUE(bpe_->Encode(s, &json_ids));
    ASSERT_TRUE(compact_bpe.Encode(s, &compact_ids));
    EXPECT_EQ(compact_ids, json_ids) << "Mismatch on: [" << s << "]";
  }

  const std::vector<std::string> lines = ReadLines(kCorpus);
  ASSERT_FALSE(lines.empty());
  for (const std::string& line : lines) {
    std::vector<int> json_ids, compact_ids;
    ASSERT_TRUE(bpe_->Encode(line, &json_ids));
    ASSERT_TRUE(compact_bpe.Encode(line, &compact_ids));
    ASSERT_EQ(compact_ids, json_ids)
        << "Mismatch on corpus line: [" << line << "]";
  }

  std::vector<int> ids;
  ASSERT_TRUE(bpe_->Encode("Hello world", &ids));
  std::string json_text, compact_text;
  ASSERT_TRUE(bpe_->Decode(ids, &json_text));
  ASSERT_TRUE(compact_bpe.Decode(ids, &compact_text));
  EXPECT_EQ(compact_text, json_text);
}

// Builds a compact byte-level BPE blob (same layout as `pack_bpe_tokenizer` in
// python/convert_from_safetensors.py) whose vocab is the 256 GPT-2 byte tokens
// (id == byte value) plus one token per merge.
std::string ByteLevelBlob(
    const std::vector<std::pair<unsigned char, unsigned char>>& merges) {
  // GPT-2 bytes_to_unicode.
  std::vector<std::string> vocab(256);
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    const bool direct = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) ||
                        (b >= 0xAE && b <= 0xFF);
    const uint32_t cp = direct ? static_cast<uint32_t>(b) : 256u + n++;
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    vocab[b] = s;
  }
  std::vector<uint32_t> merge_ids;
  for (const auto& [left, right] : merges) {
    merge_ids.push_back(left);
    merge_ids.push_back(right);
    vocab.push_back(vocab[left] + vocab[right]);
  }

  std::vector<uint32_t> words;
  words.push_back(1u << 2);  // kFlagByteLevel
  words.push_back(0);        // unk_id
  words.push_back(static_cast<uint32_t>(vocab.size()));
  for (const std::string& token : vocab) {
    const size_t num_u32 = (token.size() + 3) / 4;
    std::string padded = token;
    padded.resize(num_u32 * 4, '\0');
    words.push_back(static_cast<uint32_t>(num_u32));
    for (size_t i = 0; i < num_u32; ++i) {
      uint32_t u32;
      std::memcpy(&u32, padded.data() + 4 * i, 4);
      words.push_back(u32);
    }
  }
  words.push_back(static_cast<uint32_t>(merge_ids.size()));
  words.insert(words.end(), merge_ids.begin(), merge_ids.end());
  words.push_back(0);  // added_ids
  words.insert(words.begin(), static_cast<uint32_t>(words.size()));
  return std::string(reinterpret_cast<const char*>(words.data()),
                     words.size() * sizeof(uint32_t));
}

// The byte-level pre-tokenizer must follow the Unicode classes of the Qwen /
// GPT-4 style regex: `\p{N}` digits (e.g. full-width "１") are single-digit
// pieces, and combining marks (e.g. Thai U+0E31) are not letters. BPE merges
// must therefore not cross those piece boundaries.
TEST(BpeTokenizerByteLevelTest, UnicodeLettersAndNumbers) {
  // Merges that would only apply across a pre-tokenizer piece boundary.
  const GemmaTokenizer bpe(CreateBpeTokenizer(ByteLevelBlob({
      {'a', 0xEF},   // "a" + first byte of "１" (EF BC 91)
      {0x91, 0xEF},  // last byte of "１" + first byte of the next "１"
      {0x81, 0xE0},  // last byte of Thai "ก" (E0 B8 81) + first of U+0E31
      {'b', 'c'},    // within one letter piece
  })));

  std::vector<int> ids;
  // HuggingFace: ["a", "１", "１"].
  ASSERT_TRUE(bpe.Encode("a\xEF\xBC\x91\xEF\xBC\x91", &ids));
  EXPECT_EQ(ids, (std::vector<int>{'a', 0xEF, 0xBC, 0x91, 0xEF, 0xBC, 0x91}));

  // HuggingFace: ["ก", U+0E31].
  ASSERT_TRUE(bpe.Encode("\xE0\xB8\x81\xE0\xB8\xB1", &ids));
  EXPECT_EQ(ids, (std::vector<int>{0xE0, 0xB8, 0x81, 0xE0, 0xB8, 0xB1}));

  // Merges within a piece still apply.
  ASSERT_TRUE(bpe.Encode("bc", &ids));
  EXPECT_EQ(ids, (std::vector<int>{256 + 3}));
}

}  // namespace
}  // namespace gcpp
