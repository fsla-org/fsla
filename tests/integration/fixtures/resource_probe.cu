// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Host checks of the shared resource contracts.
#include <algorithm>
#include <array>

#include "common/resource/credit.cuh"
#include "common/resource/shard.cuh"
#include "common/resource/stage.cuh"
#include "common/resource/turn.cuh"

namespace {
namespace res = fsla::resource;

//: Detached credit tables contain only the two barrier words.
static_assert(sizeof(res::Credit) == 2 * sizeof(std::uint64_t));
static_assert(offsetof(res::Credit, ready) == 0);
static_assert(offsetof(res::Credit, free) == sizeof(std::uint64_t));
static_assert(requires(res::Credit& credit, unsigned phase, unsigned lane, bool elected) {
  credit.reserve(phase);
  credit.publish(lane);
  credit.acquire(phase);
  credit.release(elected);
});

template <unsigned Count, unsigned Depth>
bool ownership() {
  using Slot = res::ResourceSlot<unsigned>;
  static_assert(Slot::ready(0) == offsetof(Slot, credit));
  static_assert(Slot::free(128) == 128 + Slot::ready(0) + sizeof(std::uint64_t));
  res::Shards<std::array<Slot, Depth>, Count> shards{};
  res::Visit<Depth> write[Count]{}, read[Count]{};
  res::Ring runtime[Count]{};
  unsigned visits[Count]{};
  for (unsigned key = 0; key < 17 * Count * Depth; ++key) {
    const unsigned owner = (key % 3 == 1 ? 0 : key);
    const unsigned id = owner % Count;
    const auto n = visits[id]++;
    auto& cursor = write[id];
    auto& ring = runtime[id];
    if (&shards[owner] != &shards.slots[id]) return false;
    if (ring.stage() != n % Depth || ring.lap != n / Depth || ring.parity() != n / Depth % 2)
      return false;
    if (cursor.stage() != ring.stage() || cursor.parity() != ring.parity()) return false;
    if (res::Stages<Depth>::stage(n) != cursor.stage()
        || res::Stages<Depth>::parity(n) != cursor.parity())
      return false;
    auto& slot = shards[owner][cursor.stage()];
    //: Fill every stage before retiring the oldest. Check the consumer's
    //: generation on the same shard before giving its slot back.
    if (n >= Depth) {
      auto& consumer = read[id];
      if (consumer.stage() != cursor.stage() || consumer.parity() == cursor.parity()
          || slot.storage != n - Depth)
        return false;
      consumer.advance();
    }
    slot.storage = n;
    cursor.advance();
    ring.advance(Depth);
  }
  for (unsigned id = 0; id < Count; ++id) {
    for (unsigned n = visits[id] - std::min(visits[id], Depth); n < visits[id]; ++n) {
      if (shards[id][read[id].stage()].storage != n) return false;
      read[id].advance();
    }
    if (read[id].stage() != write[id].stage() || read[id].parity() != write[id].parity())
      return false;
  }
  return true;
}

template <unsigned Depth>
constexpr bool lookahead() {
  res::Visit<Depth> cursor{};
  res::Ring runtime{};
  for (unsigned i = 0; i < 8 * Depth; ++i) {
    const auto following = cursor.next();
    const auto ahead = runtime.next(Depth);
    if (cursor.stage() != i % Depth || cursor.parity() != i / Depth % 2
        || runtime.stage() != cursor.stage() || runtime.lap != i / Depth)
      return false;
    const unsigned expected = i + 1;
    if (following.stage() != expected % Depth || following.parity() != expected / Depth % 2
        || ahead.stage() != following.stage() || ahead.parity() != following.parity()
        || ahead.lap != expected / Depth)
      return false;
    //: A missed probe may be retried without consuming either generation.
    if (cursor.next().stage() != following.stage() || runtime.next(Depth).lap != ahead.lap)
      return false;
    if (i & 1) {
      cursor = following;
      runtime = ahead;
    } else {
      cursor.advance();
      runtime.advance(Depth);
    }
  }
  return true;
}

static_assert(lookahead<1>() && lookahead<2>() && lookahead<3>() && lookahead<4>() && lookahead<7>());

//: The low worker retains phase zero on close. An exhausted stream
//: must keep passing empty turns while its peer still owns stripes.
template <unsigned Warps>
bool turns() {
  for (unsigned left : {0u, 1u, 2u, 15u, 32u, 63u, 64u, 8192u})
    for (unsigned right = 0; right <= 65; ++right) {
      unsigned barrier = 0, closed = 0;
      for (unsigned window = 0; window < 3; ++window) {
        unsigned stripes[2]{left, right};
        unsigned passes = 0;
        bool finished[2]{};
        while (!finished[0] || !finished[1]) {
          if (finished[barrier] || passes > 2 * (std::max(left, right) + 1)) return false;
          if (stripes[barrier])
            --stripes[barrier];
          else {
            const auto pass = fsla::resource::TensorTurn<Warps>::close(barrier, closed);
            closed = pass.next;
            finished[barrier] = pass.finished;
            if (!pass.signal) break;
          }
          ++passes;
          barrier ^= 1;
        }
        if (!finished[0] || !finished[1] || stripes[0] || stripes[1] || barrier || closed
            || passes != 2 * (std::max(left, right) + 1))
          return false;
      }
    }
  return true;
}

}  // namespace

int main() {
  if (!ownership<1, 1>() || !ownership<2, 3>() || !ownership<3, 2>() || !ownership<4, 4>()
      || !ownership<16, 7>())
    return 1;
  if (!turns<1>() || !turns<4>() || !turns<32>()) return 2;
  return 0;
}
