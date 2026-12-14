#ifndef THIRD_PARTY_GEMMA_CPP_GEMMA_KV_TRANSCODING_H_
#define THIRD_PARTY_GEMMA_CPP_GEMMA_KV_TRANSCODING_H_

#include <cstddef>
#include <optional>
#include <vector>

#include "gemma/configs.h"
#include "hwy/aligned_allocator.h"

namespace gcpp {

// Returns the size in bytes of a single KV cache tile for a given encoding.
// Returns std::nullopt if the encoding is unsupported, or if `qkv_dim` is 0,
// unaligned for the encoding's block layout, or overflows `size_t`.
std::optional<size_t> GetTileSizeBytes(gcpp::KVEncoding encoding,
                                       size_t qkv_dim);

// Canonical representation of a single tile of K and V data decoded to float32.
// Layout: K is [tile_size, qkv_dim] contiguous, V is [tile_size, qkv_dim]
// contiguous.
struct DecodedTile {
  hwy::AlignedVector<float> k;
  hwy::AlignedVector<float> v;
  size_t qkv_dim = 0;
  size_t tile_size = 0;

  DecodedTile() = default;
  DecodedTile(size_t qkv_dim, size_t tile_size)
      : k(qkv_dim * tile_size),
        v(tile_size * qkv_dim),
        qkv_dim(qkv_dim),
        tile_size(tile_size) {}

  float& k_elem(size_t token, size_t dim) { return k[token * qkv_dim + dim]; }
  const float& k_elem(size_t token, size_t dim) const {
    return k[token * qkv_dim + dim];
  }

  float& v_elem(size_t token, size_t dim) { return v[token * qkv_dim + dim]; }
  const float& v_elem(size_t token, size_t dim) const {
    return v[token * qkv_dim + dim];
  }
};

// Allocates an aligned buffer for storing
// an encoded tile of the given encoding.
hwy::AlignedUniquePtr<char[]> AllocateEncodedTile(gcpp::KVEncoding encoding,
                                                  size_t qkv_dim);

// Decodes a single tile's K and V data from its encoded byte buffer into
// float32 using the specified encoding.
bool DecodeTile(gcpp::KVEncoding encoding,
                hwy::Span<const char> encoded_tile_data, size_t qkv_dim,
                DecodedTile* out);

// Decodes only a single tile's K data from its encoded byte buffer into
// `[KVCache::kTileSize, qkv_dim]` row-major `float32` values in `out_k`. Safe
// on unaligned `encoded_tile_data` spans. Returns false if `encoding` is
// unsupported, `encoded_tile_data` is too small, or `out_k.size()` is smaller
// than `KVCache::kTileSize * qkv_dim`.
bool DecodeTileK(gcpp::KVEncoding encoding,
                 hwy::Span<const char> encoded_tile_data, size_t qkv_dim,
                 hwy::Span<float> out_k);

// Encodes a single tile's K and V data from standard float32 into the target
// encoding. Returns false if the encoding is unsupported.
bool EncodeTile(gcpp::KVEncoding encoding, const DecodedTile& decoded,
                size_t qkv_dim, hwy::Span<char> out_encoded_tile_data);

// Convenience utility to convert a tile directly from one encoding to another.
// Return false if either encoding is unsupported or passed data is too small.
bool TranscodeTile(gcpp::KVEncoding src_encoding,
                   hwy::Span<const char> src_data,
                   gcpp::KVEncoding dst_encoding, hwy::Span<char> dst_data,
                   size_t qkv_dim);

inline size_t KMatrixAccumulationOffset_BF16(size_t qkv_dim, size_t dim,
                                             size_t token) {
  size_t g = token / 8;
  size_t t_in_g = token % 8;
  size_t ch_g = dim / 4;
  size_t ch_in_g = dim % 4;

  return ch_g * 128 + g * 32 + t_in_g * 4 + ch_in_g;
}

inline size_t VMatrixAccumulationOffset_BF16(size_t qkv_dim, size_t token,
                                             size_t dim) {
  size_t g_t = token / 16;
  size_t g_c = (dim % 4) / 2;
  size_t sub_block = (dim / 4) * 4 + g_t * 2 + g_c;

  size_t t_prime = token % 16;
  size_t c_prime = dim % 2;
  size_t g_t4 = t_prime / 4;
  size_t t_double_prime = t_prime % 4;
  size_t block_offset = g_t4 * 8 + c_prime * 4 + t_double_prime;

  return sub_block * 32 + block_offset;
}

inline size_t MatrixAccumulationOffset_Int8(size_t qkv_dim, size_t dim, size_t token) {
  const size_t tg8 = token / 8;
  const size_t t_in_g = token % 8;
  const size_t ch_g = dim / 8;
  const size_t ch_in_g = dim % 8;

  const size_t block_start = (ch_g * 4 + tg8) * 64;
  return block_start + t_in_g * 8 + ch_in_g;
}

inline size_t VMatrixAccumulationOffset_Int8(size_t qkv_dim, size_t token,
                                             size_t dim) {
  const size_t tg8 = token / 8;
  const size_t t_in_g = token % 8;
  const size_t ch_g = dim / 8;
  const size_t ch_in_g = dim % 8;

  const size_t block_start = (ch_g * 4 + tg8) * 64;
  return block_start + ch_in_g * 8 + t_in_g;
}

}  // namespace gcpp

#endif  // THIRD_PARTY_GEMMA_CPP_GEMMA_KV_TRANSCODING_H_
