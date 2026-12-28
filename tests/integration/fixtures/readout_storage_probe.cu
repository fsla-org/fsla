// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Replay the Blackwell readout's warp walk, half order and token-major stores.
#include <cstdio>
#include <vector>

#include "readout/blackwell/storage.cuh"

namespace bw = fsla::readout::blackwell;
using Build = fsla::arch::BuildTag<fsla::arch::Build{fsla::arch::kBuiltCc[0]}>;
using Storage = bw::Storage<Build>;

namespace {

bool banks() {
  for (unsigned half = 0; half < 2; ++half) {
    unsigned mask = 0;
    for (unsigned lane = 0; lane < 8; ++lane) {
      const unsigned word = lane * bw::kPiece + 4 * (half ^ bw::Slot::high_first(lane));
      mask |= 15u << (word % 32);
    }
    if (mask != ~0u) return false;
  }
  return true;
}

bool verify(unsigned batch, unsigned tokens, unsigned heads, unsigned channels, unsigned sms,
            unsigned padding = 0, std::uint64_t extra_heads = 0, unsigned extra_tokens = 0) {
  const unsigned logical = tokens - padding;
  const unsigned groups = channels / bw::kPiece;
  const auto pitch = (heads + extra_heads) * groups;
  const auto span = logical + extra_tokens;
  const auto walk = bw::Walk::open(batch, tokens, heads, channels, sms, {span * pitch, pitch, logical});
  const unsigned pieces = batch * logical * heads * groups;
  std::vector<bool> seen(pieces);
  const unsigned blocks = walk.blocks.size;
  const unsigned runs = batch * heads * walk.runs.size;
  if (blocks != (runs < sms ? runs : sms)) return false;
  for (unsigned block = 0; block <= blocks; ++block)
    if (walk.cut(block) != std::uint64_t{block} * runs / blocks) return false;
  unsigned visited = 0;
  for (unsigned block = 0; block < blocks; ++block) {
    for (unsigned warp = 0; warp < bw::kWarps; ++warp) {
      for (unsigned i = walk.cut(block) + warp; i < walk.cut(block + 1); i += bw::kWarps) {
        const auto run = walk.run(i);
        if (!run.rows || run.rows > bw::kMaxRows || run.rows * channels > bw::kNumFloats
            || run.rows % bw::kRowGroup || run.input % tokens + run.rows > tokens)
          return false;
        for (unsigned lane = 0; lane < 32; ++lane) {
          auto piece = walk.start(lane);
          for (unsigned at = 0; at < run.rows * groups; at += 32) {
            const unsigned j = at + lane;
            if (piece.group >= groups || piece.row * groups + piece.group != j) return false;
            const unsigned plane = run.input / tokens;
            const unsigned t = run.input % tokens + j / groups;
            const bool live = j < run.rows * groups && t < logical;
            if ((piece.row < run.store_rows) != live) return false;
            const auto offset = walk.offset(run, piece);
            const unsigned b = plane / heads, h = plane % heads;
            if (offset >= ((batch - 1) * span + logical - 1) * pitch + heads * groups) return false;
            if (live) {
              const auto want = ((b * span + t) * (heads + extra_heads) + h) * groups + j % groups;
              const unsigned index = ((b * logical + t) * heads + h) * groups + j % groups;
              if (offset != want || index >= pieces || seen[index]) return false;
              seen[index] = true;
              ++visited;
            }
            piece = walk.advance(piece);
          }
        }
      }
    }
  }
  return visited == pieces;
}

}  // namespace

int main() {
  if (!banks() || Storage::kDepth < 2) return 1;
  for (unsigned d = 8; d <= 128; d += 8) {
    for (unsigned logical : {1u, 63u, 64u, 65u, 129u}) {
      const unsigned physical = (logical + 63) / 64 * 64;
      if (!verify(2, physical, 3, d, 1, physical - logical, 2, 7)
          || !verify(2, physical, 3, d, 7, physical - logical, std::uint64_t{1} << 33, 5))
        return 1;
    }
    if (!verify(1, 64, 1, d, 148) || !verify(2, 192, 3, d, 7) || !verify(3, 448, 5, d, 1)
        || !verify(1, 4096, 1, d, 2)) {
      std::fprintf(stderr, "readout walk failed at width %u\n", d);
      return 1;
    }
  }
  return verify(1, 65536, 4, 64, 148) ? 0 : 1;
}
