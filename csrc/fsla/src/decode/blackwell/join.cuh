// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// A visit's nine lane sums to the head's one joint row and its BF16 output.
#pragma once

#include "common/joint_read.cuh"
#include "decode/blackwell/walk.cuh"

namespace fsla::decode::blackwell {

//: @region join
template <int Channels>
struct Join {
  //: Each lane publishes one vector and one word. Eight adjacent vector lanes cover 32 banks.
  static constexpr unsigned kGroup = Channels / 8, kMass = Channels / 4, kRow = kLanes * sizeof(Sums);
  static constexpr unsigned kJoint = (Channels + 4) * sizeof(float);

  __device__ __forceinline__ static void publish(ops::SmemAddr rows, unsigned thread, Sums sums) {
    //: Groups hold distinct leaves. XOR partners always hold the same channels.
    static_for<Channels == plan::kDecodeWidths[1] ? 2 : 3>([&](auto i) {
      constexpr int kDistance = static_cast<int>(kGroup) << decltype(i)::value;
      static_for<8>([&](auto j) {
        constexpr int k = decltype(j)::value;
        sums.value[k] += ops::lane_xor(sums.value[k], kDistance);
      });
      sums.mass += ops::lane_xor(sums.mass, kDistance);
    });
    const unsigned lane = thread % kLanes;
    const ops::SmemAddr row = rows + (thread / kLanes) * kRow;
    //: After the butterfly each group holds the same sums. Publish the low
    //: four channels from the first group and the high four from the second.
    const auto part = [&](int k) { return lane < kGroup ? sums.value[k] : sums.value[k + 4]; };
    ops::store_shared_vec16(row + lane * 16u,
                            make_uint4(__float_as_uint(part(0)), __float_as_uint(part(1)),
                                       __float_as_uint(part(2)), __float_as_uint(part(3))));
    ops::store_shared_f32(row + kLanes * 16u + lane * 4u, lane == 0 ? sums.mass : 0.0f);
    ops::rendezvous();
  }

  //: Four independent chains of four warp rows. A lane owns four consecutive channels,
  //: or the mass and its pad. Surplus lanes take a valid address.
  __device__ __forceinline__ static float4 reduce(ops::SmemAddr column) {
    float sums[4][4]{};
    static_for<kWarps>([&](auto i) {
      constexpr unsigned k = decltype(i)::value;
      const uint4 words = ops::load_shared_vec16(column + k * kRow);
      static_for<4>([&](auto j) {
        constexpr int c = decltype(j)::value;
        sums[k % 4][c] += __uint_as_float(state_page::word(words, c));
      });
    });
    const auto total = [&](int c) {
      return (sums[0][c] + sums[1][c]) + (sums[2][c] + sums[3][c]);
    };
    return make_float4(total(0), total(1), total(2), total(3));
  }

  //: Number of stretches to cover a distance x on this head, rounded up. x < 2^16.
  //: For heads <= x, x * (2^32 mod heads) < 2^32, so the high product can be one
  //: short only on an exact multiple. The residual then supplies that one.
  __device__ __forceinline__ static unsigned others(const Arguments& args, unsigned x) {
    const unsigned q = __umulhi(x, args.head_inverse);
    return q + static_cast<unsigned>(x > q * args.heads);
  }

  __device__ __forceinline__ static void finish(const Arguments& args, Stretch visit,
                                                ops::SmemAddr rows, unsigned lane) {
    //: The assembler branches around even a predicated RED. Spread the lanes
    //: past the mass over valid columns and have each add exactly zero.
    const bool live = lane <= kMass;
    const unsigned fragment = lane < kMass ? 2u * (lane % kGroup) + lane / kGroup : kMass;
    const unsigned column = (live ? fragment : lane % kMass) * 16u;
    float4 v = reduce(rows + (lane == kMass ? kLanes : lane) * 16u);
    const unsigned right = args.ctas - visit.to(args);
    if (ops::lane_any(visit.from != 0 || right != 0)) {
      const unsigned peers = others(args, visit.from) + others(args, right);
      void* joint = ops::gather_wide(args.joint, visit.head, kJoint);
      auto* p = static_cast<float*>(ops::gather_ptr(joint, column));
      int* count = args.arrivals + visit.head;
      ops::red_global_add_v4_f32(p, live ? v.x : 0.0f, live ? v.y : 0.0f,
                                 live ? v.z : 0.0f, live ? v.w : 0.0f);
      //: The leader releases every contributing lane's reductions. Its acquire reaches
      //: all lanes before the last arrival reads the row. Earlier arrivals never wait.
      ops::warp_sync();
      const int old = ops::atom_global_add_acq_rel_if(count, 1, lane == 0, -1);
      ops::warp_sync();
      if (!ops::lane_any(old == static_cast<int>(peers))) return;
      unsigned words[4];
      ops::load_global_words<4>(p, words);
      ops::warp_sync();
      ops::store_global_u128_if(p, make_uint4(0u, 0u, 0u, 0u), lane <= kMass);
      ops::store_global_u32_if(count, 0u, lane == 0);
      v = make_float4(__uint_as_float(words[0]), __uint_as_float(words[1]),
                      __uint_as_float(words[2]), __uint_as_float(words[3]));
    }
    float inverse = 0.0f;
    if (lane == kMass) inverse = fsla::joint_inverse(v.x, args.eps);
    inverse = ops::lane_broadcast(inverse, kMass);
    const uint2 pairs = make_uint2(fsla::joint_quotients(v.x, v.y, inverse),
                                   fsla::joint_quotients(v.z, v.w, inverse));
    void* out = ops::gather_wide(args.out, visit.head, args.channels * 2u);
    ops::store_global_u64_if(ops::gather_ptr(out, 8u * fragment), pairs, fragment * 4u < args.channels);
  }
};

}  // namespace fsla::decode::blackwell
