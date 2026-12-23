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

bool verify(unsigned batch, unsigned tokens, unsigned heads, unsigned channels, unsigned sms) {
  const auto walk = bw::Walk::open(batch, tokens, heads, channels, sms);
  const unsigned groups = channels / bw::kPiece;
  const unsigned pieces = batch * tokens * heads * groups;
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
          for (unsigned j = lane; j < run.rows * groups; j += 32) {
            if (piece.group >= groups || piece.row * groups + piece.group != j) return false;
            const unsigned row = run.input + piece.row;
            const unsigned plane = row / tokens;
            const unsigned want = (plane / heads * tokens + row % tokens) * heads + plane % heads;
            const unsigned output = run.output + piece.row * heads;
            const unsigned at = output * groups + piece.group;
            if (output != want || at >= pieces || seen[at]) return false;
            seen[at] = true;
            ++visited;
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
    if (!verify(1, 64, 1, d, 148) || !verify(2, 192, 3, d, 7) || !verify(3, 448, 5, d, 1)
        || !verify(1, 4096, 1, d, 2)) {
      std::fprintf(stderr, "readout walk failed at width %u\n", d);
      return 1;
    }
  }
  return verify(1, 65536, 4, 64, 148) ? 0 : 1;
}
