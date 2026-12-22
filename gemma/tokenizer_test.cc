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

#include "gemma/tokenizer.h"

#include <stddef.h>

#include <string>
#include <vector>

#include "gemma/configs.h"
#include "gtest/gtest.h"
#include "io/io.h"

namespace gcpp {
namespace {

class ChatTurnsTest : public ::testing::Test {
 protected:
  ChatTurnsTest()
      : tokenizer_(
            ReadFileToString(Path("tokenizer/testdata/tokenizer.model"))),
        chat_template_(tokenizer_, Model::GEMMA3_1B) {}

  std::vector<int> Encode(const std::string& text) const {
    std::vector<int> ids;
    EXPECT_TRUE(tokenizer_.Encode(text, &ids));
    return ids;
  }

  std::vector<int> Wrap(size_t pos, const std::vector<ChatTurn>& turns,
                        PromptWrapping wrapping = PromptWrapping::GEMMA_IT) {
    return WrapAndTokenize(tokenizer_, chat_template_, wrapping, pos, turns);
  }

  const ChatTurn user1_{.is_model = false, .text = "Hi, I am Alice."};
  const ChatTurn model1_{.is_model = true, .text = "Hello Alice!"};
  const ChatTurn user2_{.is_model = false, .text = "What is my name?"};

  GemmaTokenizer tokenizer_;
  GemmaChatTemplate chat_template_;
};

TEST_F(ChatTurnsTest, SingleTurnMatchesPrompt) {
  EXPECT_EQ(Wrap(0, {user1_}),
            WrapAndTokenize(tokenizer_, chat_template_,
                            PromptWrapping::GEMMA_IT, 0, user1_.text));
}

TEST_F(ChatTurnsTest, HistoryHasEachControlTokenOnce) {
  std::vector<int> expected = Encode(
      "<start_of_turn>user\nHi, I am Alice.<end_of_turn>\n"
      "<start_of_turn>model\nHello Alice!<end_of_turn>\n"
      "<start_of_turn>user\nWhat is my name?<end_of_turn>\n"
      "<start_of_turn>model\n");
  expected.insert(expected.begin(), BOS_ID);
  EXPECT_EQ(Wrap(0, {user1_, model1_, user2_}), expected);
}

TEST_F(ChatTurnsTest, ContinuationMatchesHistory) {
  std::vector<int> tokens = Wrap(0, {user1_, model1_});
  const std::vector<int> next = Wrap(tokens.size(), {user2_});
  tokens.insert(tokens.end(), next.begin(), next.end());
  EXPECT_EQ(tokens, Wrap(0, {user1_, model1_, user2_}));
}

TEST_F(ChatTurnsTest, PretrainedHasNoControlTokens) {
  std::vector<int> expected = {BOS_ID};
  for (const ChatTurn& turn : {user1_, model1_, user2_}) {
    const std::vector<int> ids = Encode(turn.text);
    expected.insert(expected.end(), ids.begin(), ids.end());
  }
  EXPECT_EQ(Wrap(0, {user1_, model1_, user2_}, PromptWrapping::GEMMA_PT),
            expected);
}

}  // namespace
}  // namespace gcpp
