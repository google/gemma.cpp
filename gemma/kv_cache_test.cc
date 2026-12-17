#include "gemma/kv_cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "compression/types.h"
#include "gemma/configs.h"
#include "gemma/gemma_args.h"
#include "util/mat.h"
#include "util/threading_context.h"
#include "hwy/base.h"
namespace gcpp {
namespace {

TEST(KVCacheTest, ToPtr) {
  ModelConfig model_config;
  model_config.max_seq_len = 1024;
  model_config.num_layers = 2;
  for (int i = 0; i < model_config.num_layers; ++i) {
    model_config.layer_configs.push_back(LayerConfig());
    model_config.layer_configs.back().kv_heads = 4;
    model_config.layer_configs.back().qkv_dim = 256;
    model_config.attention_window_sizes.push_back(1024);
  }
  InferenceArgs inference_args;
  inference_args.seq_len = 1024;
  RuntimeConfig runtime_config;
  runtime_config.attention_impl = AttentionImpl::kFlash;
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);
  std::vector<KVCache> caches;
  caches.emplace_back(model_config, inference_args, runtime_config,
                      ctx.allocator);
  inference_args.seq_len = 512;
  caches.emplace_back(model_config, inference_args, runtime_config,
                      ctx.allocator);

  KVCachePtr ptr0 = caches[0].ToPtr();
  KVCachePtr ptr1 = caches[1].ToPtr();
  if (caches[0].IsTiled()) {
    EXPECT_EQ(ptr0.cache, &caches[0]);
    EXPECT_EQ(ptr1.cache, &caches[1]);
  } else {
    EXPECT_EQ(ptr0.kv_cache.Row(0), caches[0].kv_cache.Row(0));
    EXPECT_EQ(ptr1.kv_cache.Row(0), caches[1].kv_cache.Row(0));
  }
}

TEST(KVCacheTest, EncoderDecoderUsesDecoderLayerConfig) {
  ModelConfig model_config(Model::T5GEMMA_S_S, Type::kSFP,
                           PromptWrapping::GEMMA_PT);
  ASSERT_TRUE(model_config.is_encoder_decoder);
  ASSERT_FALSE(model_config.decoder_layer_configs.empty());
  InferenceArgs inference_args;
  inference_args.seq_len = 128;
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);

  KVCache cache(model_config, inference_args, ctx.allocator);

  EXPECT_EQ(cache.num_layers, model_config.decoder_layer_configs.size());
  EXPECT_EQ(cache.kv_heads, model_config.decoder_layer_configs[0].kv_heads);
  EXPECT_EQ(cache.qkv_dim, model_config.decoder_layer_configs[0].qkv_dim);
  EXPECT_EQ(cache.kv_cache.Cols(), model_config.KVCacheCols());
  RuntimeConfig runtime_config;
  runtime_config.attention_impl = AttentionImpl::kFlash;
  KVCache runtime_cache(model_config, inference_args, runtime_config,
                        ctx.allocator);
  EXPECT_FALSE(runtime_cache.kv_is_scratch);
  EXPECT_EQ(runtime_cache.kv_cache.Rows(), inference_args.seq_len);
  EXPECT_EQ(runtime_cache.kv_cache.Cols(), model_config.KVCacheCols());
}

// Layers that reuse an earlier layer's K/V own no region of the cache.
TEST(KVCacheTest, SharedLayersReserveNoCache) {
  ModelConfig model_config(Model::GEMMA4_2B, Type::kSFP,
                           PromptWrapping::GEMMA_IT);
  InferenceArgs inference_args;
  inference_args.seq_len = 1024;
  RuntimeConfig runtime_config;
  runtime_config.attention_impl = AttentionImpl::kFlash;
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);

  KVCache cache(model_config, inference_args, runtime_config, ctx.allocator);

  // Layer 15 reuses layer 13's K/V, per ConfigGemma4_2B_LM
  EXPECT_EQ(cache.layer_flat_offsets[15], cache.layer_flat_offsets[13]);
  EXPECT_EQ(cache.layer_k_v_offsets[15], cache.layer_k_v_offsets[13]);
  EXPECT_EQ(cache.layer_kv_head_offsets[15], cache.layer_kv_head_offsets[13]);
  EXPECT_TRUE(cache.kv_is_scratch);
  // Global layers project 1024 values; local layers project only 512.
  EXPECT_EQ(cache.kv_cache.Cols(), 1024);
}

TEST(KVCacheTest, FlashScratchPreservesSequenceAndHistory) {
  ModelConfig config(Model::GEMMA3_270M, Type::kSFP, PromptWrapping::GEMMA_IT);
  config.num_layers = 2;
  config.layer_configs.resize(2);
  config.attention_window_sizes.resize(2);
  InferenceArgs args;
  args.seq_len = 32768;
  RuntimeConfig runtime;
  runtime.attention_impl = AttentionImpl::kFlash;
  runtime.prefill_tbatch_size = 16;
  ThreadingArgs threading;
  ThreadingContext ctx(threading);
  KVCache cache(config, args, runtime, ctx.allocator);
  ASSERT_TRUE(cache.kv_is_scratch);
  EXPECT_EQ(cache.SeqLen(), 32768);
  EXPECT_EQ(cache.ToPtr().SeqLen(), 32768);
  EXPECT_FALSE(cache.ToPtr().IsEmpty());
  EXPECT_EQ(cache.kv_cache.Rows(), 16);
  EXPECT_EQ(cache.kv_cache.Cols(), config.layer_configs[0].CacheLayerSize());
  EXPECT_FALSE(cache.compact_kv_cache_ptr.HasPtr());

  cache.ZeroInit();
  cache.k_cache.Row(32767)[0] = hwy::BF16FromF32(3.0f);
  cache.v_cache.Row(32767)[0] = hwy::BF16FromF32(5.0f);
  cache.EnsureProjectionRows(33, cache.kv_cache.Cols());
  EXPECT_EQ(cache.kv_cache.Rows(), 33);
  cache.EnsureProjectionRows(1, cache.kv_cache.Cols());
  EXPECT_EQ(cache.kv_cache.Rows(), 33);
  const size_t wider_cols = 2 * cache.kv_cache.Cols();
  cache.EnsureProjectionRows(1, wider_cols);
  EXPECT_EQ(cache.kv_cache.Rows(), 33);
  EXPECT_EQ(cache.kv_cache.Cols(), wider_cols);
  ZeroInit(cache.kv_cache);
  KVCache copy = cache.Copy();
  EXPECT_TRUE(copy.kv_is_scratch);
  EXPECT_EQ(copy.SeqLen(), 32768);
  EXPECT_EQ(hwy::F32FromBF16(copy.k_cache.Row(32767)[0]), 3.0f);
  EXPECT_EQ(hwy::F32FromBF16(copy.v_cache.Row(32767)[0]), 5.0f);
  EXPECT_NE(copy.k_cache.Row(0), cache.k_cache.Row(0));
}

// Copy() of a tiled cache must deep-copy both the local and global tiles, and
// GetPointers() of the copy must return the copy's tiles.
TEST(KVCacheTest, CopyTiledCache) {
  ModelConfig model_config;
  model_config.max_seq_len = 1024;
  model_config.num_layers = 2;
  for (int i = 0; i < model_config.num_layers; ++i) {
    model_config.layer_configs.push_back(LayerConfig());
    model_config.layer_configs.back().kv_heads = 2;
    model_config.layer_configs.back().qkv_dim = 64;
  }
  model_config.attention_window_sizes = {256, 1024};  // local, global
  InferenceArgs inference_args;
  inference_args.seq_len = 1024;
  ThreadingArgs threading_args;
  ThreadingContext ctx(threading_args);

  for (size_t i = 0; i < static_cast<size_t>(AttentionImpl::kSentinel); ++i) {
    RuntimeConfig runtime_config;
    runtime_config.attention_impl = static_cast<AttentionImpl>(i);
    if (!IsTiledAttention(runtime_config.attention_impl)) continue;
    KVCache cache(model_config, inference_args, runtime_config, ctx.allocator);
    EXPECT_FALSE(cache.kv_cache.HasPtr());
    EXPECT_FALSE(cache.k_cache.HasPtr());
    EXPECT_FALSE(cache.v_cache.HasPtr());
    EXPECT_FALSE(cache.ToPtr().IsEmpty());
    EXPECT_EQ(cache.SeqLen(), 1024u);
    EXPECT_EQ(cache.ToPtr().SeqLen(), 1024u);
    // Mark a tile of the second head of each layer.
    for (int layer = 0; layer < 2; ++layer) {
      MatPtr tiles = cache.GetPointers(layer, 1, 0, layer == 1).back();
      tiles.RowBytes(1)[0] = 1 + layer;
    }

    KVCache copy = cache.Copy();
    EXPECT_FALSE(copy.kv_cache.HasPtr());
    EXPECT_FALSE(copy.k_cache.HasPtr());
    EXPECT_FALSE(copy.v_cache.HasPtr());
    EXPECT_FALSE(copy.ToPtr().IsEmpty());
    EXPECT_EQ(copy.SeqLen(), 1024u);
    for (int layer = 0; layer < 2; ++layer) {
      const MatPtr from = cache.GetPointers(layer, 1, 0, layer == 1).back();
      const MatPtr to = copy.GetPointers(layer, 1, 0, layer == 1).back();
      EXPECT_NE(to.RowBytes(1), from.RowBytes(1));
      EXPECT_EQ(to.RowBytes(1)[0], 1 + layer);
      EXPECT_EQ(to.GetType(), from.GetType());
      EXPECT_EQ(to.GetLayout(), from.GetLayout());
    }
  }
}

// Wider layers preceding narrower layers must keep the max tile stride for both
// global and local tiled KV caches.
TEST(KVCacheTest, HeterogeneousTiledCacheRetainsMaxTileLength) {
  ModelConfig model_config;
  model_config.max_seq_len = 1024;
  model_config.num_layers = 4;
  const uint32_t qkv_dims[4] = {256, 64, 512, 128};
  model_config.attention_window_sizes = {256, 256, 1024, 1024};
  for (size_t i = 0; i < 4; ++i) {
    LayerConfig lc;
    lc.kv_heads = 2;
    lc.qkv_dim = qkv_dims[i];
    model_config.layer_configs.push_back(lc);
  }
  InferenceArgs inference_args;
  inference_args.seq_len = 1024;
  RuntimeConfig runtime_config;
  runtime_config.attention_impl = AttentionImpl::kFlashTransposedQs;
  ThreadingContext ctx{ThreadingArgs()};

  KVCache cache(model_config, inference_args, runtime_config, ctx.allocator);
  EXPECT_EQ(cache.compact_local_kv_cache_ptr.Cols(),
            KVCache::kTileSize * 2u * 256u);
  EXPECT_EQ(cache.compact_kv_cache_ptr.Cols(),
            KVCache::kTileSize * 2u * 512u);

  // Wrapped local slices for shorter layers must keep the shared storage stride
  // so multi-tile reads/writes advance to the true tile rows.
  std::vector<MatPtr> ptrs = cache.GetPointers(
      /*layer_idx=*/1, /*kv_head_idx=*/0,
      /*start_pos=*/static_cast<int>(KVCache::kTileSize),
      /*is_global_layer=*/false);
  ASSERT_EQ(ptrs.size(), 2u);
  EXPECT_EQ(ptrs[0].Cols(), KVCache::kTileSize * 2u * 64u);
  EXPECT_EQ(ptrs[0].Stride(), ptrs[1].Stride());
  EXPECT_EQ(ptrs[0].Stride(), cache.compact_local_kv_cache_ptr.Stride());
  EXPECT_EQ(ptrs[0].GetLayout(), ptrs[1].GetLayout());
  ASSERT_GE(ptrs[0].Rows(), 2u);
  EXPECT_EQ(ptrs[0].RowBytes(0), ptrs[1].RowBytes(1));
  EXPECT_EQ(ptrs[0].RowBytes(1), ptrs[1].RowBytes(2));
}

// Encoder-decoder caches with heterogeneous decoder layers track per-layer flat
// and KV-head offsets and handle empty decoder_attention_window_sizes safely.
TEST(KVCacheTest, T5HeterogeneousDecoderOffsetsAndMissingWindows) {
  ModelConfig t5(Model::T5GEMMA_S_S, Type::kF32, PromptWrapping::GEMMA_PT);
  t5.max_seq_len = 64;
  t5.num_layers = 0;
  t5.layer_configs.clear();
  t5.decoder_num_layers = 2;
  t5.decoder_layer_configs.resize(2);
  t5.decoder_layer_configs[0].kv_heads = 1;
  t5.decoder_layer_configs[0].qkv_dim = 64;
  t5.decoder_layer_configs[1].kv_heads = 3;
  t5.decoder_layer_configs[1].qkv_dim = 128;
  t5.decoder_attention_window_sizes.clear();

  InferenceArgs inf;
  inf.seq_len = 64;
  RuntimeConfig rt;
  rt.attention_impl = AttentionImpl::kFlash;
  ThreadingContext ctx{ThreadingArgs()};

  KVCache cache(t5, inf, rt, ctx.allocator);
  EXPECT_EQ(cache.SeqLen(), 64u);
  ASSERT_EQ(cache.layer_flat_offsets.size(), 2u);
  EXPECT_EQ(cache.layer_flat_offsets[0], 0u);
  EXPECT_EQ(cache.layer_flat_offsets[1],
            t5.decoder_layer_configs[0].CacheLayerSize());
  EXPECT_EQ(cache.layer_kv_head_offsets[1], 1u);
}

}  // namespace
}  // namespace gcpp
