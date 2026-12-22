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

// HTTP API server for gemma.cpp with SSE support

#include <signal.h>
#include <stdint.h>
#include <stdio.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>  // NOLINT
#include <unordered_map>
#include <utility>
#include <vector>

// HTTP server library
#undef CPPHTTPLIB_OPENSSL_SUPPORT
#undef CPPHTTPLIB_ZLIB_SUPPORT
#include "httplib.h"

// JSON library
#include "gemma/gemma.h"
#include "gemma/gemma_args.h"
#include "gemma/tokenizer.h"
#include "ops/matmul.h"
#include "util/args.h"
#include "hwy/base.h"
#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace gcpp {

static std::atomic<bool> server_running{true};

// Server state holding model and KV caches
struct ServerState {
  std::unique_ptr<Gemma> gemma;
  MatMulEnv* env;
  ThreadingContext* ctx;

  // Session-based KV cache storage
  struct Session {
    std::unique_ptr<KVCache> kv_cache;
    size_t abs_pos = 0;
    std::chrono::steady_clock::time_point last_access;
  };

  // Lock ordering: always acquire sessions_mutex before inference_mutex.
  std::unordered_map<std::string, std::shared_ptr<Session>> sessions;
  std::mutex sessions_mutex;
  std::mutex inference_mutex;

  // Cleanup old sessions after 30 minutes of inactivity.
  // Sessions currently in use are kept alive by shared_ptr held by handlers.
  void CleanupOldSessions() {
    std::lock_guard<std::mutex> lock(sessions_mutex);
    auto now = std::chrono::steady_clock::now();
    for (auto it = sessions.begin(); it != sessions.end();) {
      if (it->second.use_count() <= 1 &&
          now - it->second->last_access > std::chrono::minutes(30)) {
        it = sessions.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Get or create session with KV cache. Returns shared_ptr so the session
  // remains alive even if erased from the map by cleanup.
  std::shared_ptr<Session> GetOrCreateSession(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(sessions_mutex);
    auto& session = sessions[session_id];
    if (!session) {
      session = std::make_shared<Session>();
      session->kv_cache = std::make_unique<KVCache>(
          gemma->Config(), InferenceArgs(), env->ctx.allocator);
    }
    session->last_access = std::chrono::steady_clock::now();
    return session;
  }

  // Refreshes last_access after inference finishes so long-running or queued
  // requests are not evicted immediately on completion. Must not be called
  // while holding inference_mutex.
  void TouchSession(const std::shared_ptr<Session>& session) {
    if (!session) return;
    std::lock_guard<std::mutex> lock(sessions_mutex);  // NOLINT(build/c++11)
    session->last_access = std::chrono::steady_clock::now();
  }
};

// Generate a unique session ID
std::string GenerateSessionId() {
  static std::atomic<uint64_t> counter{0};
  std::stringstream ss;
  ss << "session_" << std::hex
     << std::chrono::steady_clock::now().time_since_epoch().count() << "_"
     << counter.fetch_add(1);
  return ss.str();
}

// Returns the turns in `contents`. A missing role means user. Throws
// `std::invalid_argument` if there is no text or the first turn is not from the
// user.
std::vector<ChatTurn> ParseTurns(const json& request) {
  if (!request.contains("contents")) {
    throw std::invalid_argument("Missing 'contents' field");
  }

  std::vector<ChatTurn> turns;
  for (const auto& content : request["contents"]) {
    const std::string role = content.value("role", "user");
    if (role != "user" && role != "model") continue;
    if (!content.contains("parts")) continue;

    ChatTurn turn{.is_model = role == "model"};
    for (const auto& part : content["parts"]) {
      if (part.contains("text")) turn.text += part["text"].get<std::string>();
    }
    if (!turn.text.empty()) turns.push_back(std::move(turn));
  }

  if (turns.empty()) {
    throw std::invalid_argument("No text in 'contents'");
  }
  if (turns[0].is_model) {
    throw std::invalid_argument("The first turn must have the role 'user'");
  }
  return turns;
}

// Parse generation config
RuntimeConfig ParseGenerationConfig(const json& request,
                                    const ModelConfig& model_config) {
  RuntimeConfig config;
  config.verbosity = 0;

  // Set defaults matching public API
  config.temperature = 1.0f;
  config.top_k = 1;
  config.max_generated_tokens = 8192;

  if (request.contains("generationConfig")) {
    auto& gen_config = request["generationConfig"];

    if (gen_config.contains("temperature")) {
      config.temperature = gen_config["temperature"].get<float>();
    }
    if (gen_config.contains("topK")) {
      // Clamp to a safe range: TopK() asserts k != 0 and k <= vocab_size, and
      // a negative int would wrap to a huge size_t. 1024 is well above any
      // useful sampling cutoff and well below the smallest Gemma vocab.
      const size_t vocab_size = model_config.vocab_size;
      const int64_t max_top_k =
          vocab_size > 0
              ? static_cast<int64_t>(HWY_MIN(size_t{1024}, vocab_size))
              : 1024;
      int64_t top_k = gen_config["topK"].get<int64_t>();
      top_k = std::clamp(top_k, static_cast<int64_t>(1), max_top_k);
      config.top_k = static_cast<size_t>(top_k);
    }
    if (gen_config.contains("maxOutputTokens")) {
      const int64_t max_seq_len =
          model_config.max_seq_len > 0
              ? static_cast<int64_t>(model_config.max_seq_len)
              : 8192;
      int64_t max_tokens = gen_config["maxOutputTokens"].get<int64_t>();
      max_tokens =
          std::clamp(max_tokens, static_cast<int64_t>(0), max_seq_len);
      config.max_generated_tokens = static_cast<size_t>(max_tokens);
    }
  }

  return config;
}

// Unified response formatter - creates consistent format regardless of request
// type
json CreateAPIResponse(const std::string& text,
                       bool is_streaming_chunk = false) {
  json response = {
      {"candidates",
       {{{"content", {{"parts", {{{"text", text}}}}, {"role", "model"}}},
         {"index", 0}}}},
      {"promptFeedback", {{"safetyRatings", json::array()}}}};

  // Only add finishReason for non-streaming chunks
  if (!is_streaming_chunk) {
    response["candidates"][0]["finishReason"] = "STOP";
  }

  return response;
}

json ErrorResponse(const std::string& message) {
  return {{"error", {{"message", message}}}};
}

// Generates the reply to `turns`, calls `on_text` with the text of each token
// and returns the usage metadata. Caller must hold `inference_mutex`.
json GenerateReply(ServerState& state, ServerState::Session& session,
                   const json& request, const std::vector<ChatTurn>& turns,
                   const std::function<void(const std::string&)>& on_text) {
  const Gemma& gemma = *state.gemma;
  const std::vector<int> prompt =
      WrapAndTokenize(gemma.Tokenizer(), gemma.ChatTemplate(),
                      gemma.Config().wrapping, session.abs_pos, turns);

  // `stream_token` is first called for each prompt token.
  size_t num_streamed = 0;
  RuntimeConfig runtime_config = ParseGenerationConfig(request, gemma.Config());
  runtime_config.stream_token = [&](int token, float) {
    const bool in_prompt = num_streamed < prompt.size();
    ++num_streamed;
    if (in_prompt || gemma.Config().IsEOS(token)) return true;

    std::string token_text;
    gemma.Tokenizer().Decode(std::vector<int>{token}, &token_text);
    on_text(token_text);
    return true;
  };

  TimingInfo timing_info = {.verbosity = 0};
  gemma.Generate(runtime_config, prompt, session.abs_pos, /*prefix_end=*/0,
                 *session.kv_cache, *state.env, timing_info);

  // The last token is not in the KV cache. It is either EOS, which is not part
  // of the dialog, or lost because we reached `max_generated_tokens`. The next
  // turn starts in its place.
  HWY_ASSERT(num_streamed >= prompt.size());
  session.abs_pos += num_streamed - 1;

  return {{"promptTokenCount", prompt.size()},
          {"candidatesTokenCount", num_streamed - prompt.size()},
          {"totalTokenCount", num_streamed}};
}

// Handle generateContent endpoint (non-streaming)
void HandleGenerateContentNonStreaming(ServerState& state,
                                       const httplib::Request& req,
                                       httplib::Response& res) {
  std::shared_ptr<ServerState::Session> session;
  try {
    const json request = json::parse(req.body);
    const std::vector<ChatTurn> turns = ParseTurns(request);

    // Get or create session (acquires sessions_mutex, then releases it).
    session = state.GetOrCreateSession(
        request.value("sessionId", GenerateSessionId()));

    std::string output;
    json usage;
    {
      // Lock for inference (after sessions_mutex is released).
      std::lock_guard<std::mutex> lock(state.inference_mutex);
      usage = GenerateReply(state, *session, request, turns,
                            [&](const std::string& text) { output += text; });
    }
    state.TouchSession(session);

    json response = CreateAPIResponse(output, false);
    response["usageMetadata"] = usage;
    res.set_content(response.dump(), "application/json");

  } catch (const json::exception& e) {
    state.TouchSession(session);
    res.status = 400;
    res.set_content(
        ErrorResponse(std::string("JSON parsing error: ") + e.what()).dump(),
        "application/json");
  } catch (const std::invalid_argument& e) {
    res.status = 400;
    res.set_content(ErrorResponse(e.what()).dump(), "application/json");
  } catch (const std::exception& e) {
    state.TouchSession(session);
    res.status = 500;
    res.set_content(
        ErrorResponse(std::string("Server error: ") + e.what()).dump(),
        "application/json");
  }
}

// Handle streamGenerateContent endpoint with SSE)
void HandleGenerateContentStreaming(ServerState& state,
                                    const httplib::Request& req,
                                    httplib::Response& res) {
  try {
    const json request = json::parse(req.body);
    const std::vector<ChatTurn> turns = ParseTurns(request);

    // Get or create session (acquires sessions_mutex, then releases it).
    const std::string session_id =
        request.value("sessionId", GenerateSessionId());
    auto session = state.GetOrCreateSession(session_id);

    // Set up SSE headers
    res.set_header("Content-Type", "text/event-stream");
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_header("X-Session-Id", session_id);

    // Set up chunked content provider for SSE. The lambda captures `session`
    // by value (shared_ptr copy), keeping the session alive even if cleanup
    // erases it from the map.
    res.set_chunked_content_provider(
        "text/event-stream", [&state, request, turns, session](
                                 size_t offset, httplib::DataSink& sink) {
          const auto send = [&sink](const std::string& data) {
            const std::string event = "data: " + data + "\n\n";
            sink.write(event.data(), event.size());
          };
          try {
            json final_event = CreateAPIResponse("", false);
            {
              // Lock for inference (sessions_mutex is NOT held here --
              // consistent ordering: sessions_mutex before inference_mutex).
              std::lock_guard<std::mutex> lock(state.inference_mutex);
              final_event["usageMetadata"] =
                  GenerateReply(state, *session, request, turns,
                                [&](const std::string& text) {
                                  send(CreateAPIResponse(text, true).dump());
                                });
            }
            state.TouchSession(session);

            send(final_event.dump());
            send("[DONE]");

            // Ensure all data is sent
            sink.done();
            return false;  // End streaming
          } catch (const std::exception& e) {
            state.TouchSession(session);
            send(ErrorResponse(e.what()).dump());
            return false;
          }
        });
  } catch (const json::exception& e) {
    res.status = 400;
    res.set_content(
        ErrorResponse(std::string("JSON parsing error: ") + e.what()).dump(),
        "application/json");
  } catch (const std::invalid_argument& e) {
    res.status = 400;
    res.set_content(ErrorResponse(e.what()).dump(), "application/json");
  }
}

// Handle models list endpoint
void HandleListModels(ServerState& state, const InferenceArgs& inference,
                      const httplib::Request& req, httplib::Response& res) {
  json response = {
      {"models",
       {{{"name", "models/" + inference.model},
         {"version", "001"},
         {"displayName", inference.model},
         {"description", inference.model + " model running locally"},
         {"inputTokenLimit", 8192},
         {"outputTokenLimit", 8192},
         {"supportedGenerationMethods",
          json::array({"generateContent", "streamGenerateContent"})},
         {"temperature", 1.0},
         {"topK", 1}}}}};

  res.set_content(response.dump(), "application/json");
}

// void HandleShutdown(int signal) {
//   std::cerr << "\nShutting down server..." << std::endl;
//   server_running = false;
// }

void RunServer(const GemmaArgs& args) {
  std::cerr << "Loading model..." << std::endl;

  // Initialize model
  ThreadingContext ctx(args.threading);
  MatMulEnv env(ctx);
  ServerState state;
  state.gemma = std::make_unique<Gemma>(args, ctx);
  state.env = &env;
  state.ctx = &ctx;

  const InferenceArgs& inference = args.inference;

  httplib::Server server;

  // Set up routes
  server.Get(
      "/", [&inference](const httplib::Request&, httplib::Response& res) {
        res.set_content("API Server (gemma.cpp) - Use POST /v1beta/models/" +
                            inference.model + ":generateContent",
                        "text/plain");
      });

  // API endpoints
  server.Get("/v1beta/models", [&state, &inference](const httplib::Request& req,
                                                    httplib::Response& res) {
    HandleListModels(state, inference, req, res);
  });

  std::string model_endpoint = "/v1beta/models/" + inference.model;
  server.Post(model_endpoint + ":generateContent",
              [&state](const httplib::Request& req, httplib::Response& res) {
                HandleGenerateContentNonStreaming(state, req, res);
              });

  server.Post(model_endpoint + ":streamGenerateContent",
              [&state](const httplib::Request& req, httplib::Response& res) {
                HandleGenerateContentStreaming(state, req, res);
              });

  // Periodic cleanup of old sessions
  std::thread cleanup_thread([&state]() {
    while (server_running) {
      std::this_thread::sleep_for(std::chrono::minutes(5));
      state.CleanupOldSessions();
    }
  });

  std::cerr << "Starting API server on port " << inference.port << std::endl;
  std::cerr << "Model loaded successfully" << std::endl;
  std::cerr << "Endpoints:" << std::endl;
  std::cerr << "  POST /v1beta/models/" << inference.model << ":generateContent"
            << std::endl;
  std::cerr << "  POST /v1beta/models/" << inference.model
            << ":streamGenerateContent (SSE)" << std::endl;
  std::cerr << "  GET  /v1beta/models" << std::endl;

  if (!server.listen("0.0.0.0", inference.port)) {
    std::cerr << "Failed to start server on port " << inference.port
              << std::endl;
  }

  cleanup_thread.join();
}

}  // namespace gcpp

int main(int argc, char** argv) {
  gcpp::InternalInit();

  gcpp::ConsumedArgs consumed(argc, argv);
  gcpp::GemmaArgs args(argc, argv, consumed);

  if (gcpp::HasHelp(argc, argv)) {
    fprintf(
        stderr,
        "\n\nAPI server for gemma.cpp\n"
        "========================\n\n"
        "  --port PORT      Server port (default: 8080)\n"
        "  --model MODEL    Model name for endpoints (default: gemma3-4b)\n");
    args.Help();
    return 0;
  }

  consumed.AbortIfUnconsumed();

  // // Set up signal handler
  // signal(SIGINT, gcpp::HandleShutdown);
  // signal(SIGTERM, gcpp::HandleShutdown);

  gcpp::RunServer(args);

  return 0;
}
