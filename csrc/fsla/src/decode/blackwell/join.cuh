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
  //: Two half-warp groups need all vector lanes. Keep their masses side by
  //: side in the first warp's spare words, one word per contributing warp.
  static constexpr bool kSeparate = Piece<Channels>::kGroup == kLanes / 2;
  static constexpr unsigned kGroup = Piece<Channels>::kGroup, kColumns = Channels / 4,
                            kMassLane = kSeparate ? 0 : kColumns, kRow = kLanes * sizeof(Sums);
  static constexpr unsigned kJoint = (Channels + 4) * sizeof(float);

  __device__ __forceinline__ static void publish(ops::SmemAddr rows, unsigned thread, Sums sums) {
    //: Groups hold distinct leaves. XOR partners always hold the same channels.
    static_for<Piece<Channels>::kBits>([&](auto i) {
      constexpr int kDistance = static_cast<int>(kGroup) << decltype(i)::value;
      static_for<8>([&](auto j) {
        constexpr int k = decltype(j)::value;
        sums.value[k] += ops::lane_xor(sums.value[k], kDistance);
      });
      sums.mass += ops::lane_xor(sums.mass, kDistance);
    });
    const unsigned lane = thread % kLanes;
    const ops::SmemAddr row = rows + (thread / kLanes) * kRow;
    //: The first two groups publish the low and high halves of identical sums.
    const auto part = [&](int k) { return lane < kGroup ? sums.value[k] : sums.value[k + 4]; };
    ops::store_shared_vec16(row + lane * 16u,
                            make_uint4(__float_as_uint(part(0)), __float_as_uint(part(1)),
                                       __float_as_uint(part(2)), __float_as_uint(part(3))));
    if constexpr (kSeparate) {
      ops::store_shared_f32_if(rows + kLanes * 16u + (thread / kLanes) * 4u, sums.mass, lane == 0);
    } else {
      ops::store_shared_f32(row + kLanes * 16u + lane * 4u, lane == 0 ? sums.mass : 0.0f);
    }
    ops::rendezvous();
  }

  //: Reduce four independent chains of four warp rows per four-channel column.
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
    const auto total = [&](int c) { return (sums[0][c] + sums[1][c]) + (sums[2][c] + sums[3][c]); };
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
    //: Surplus lanes add zero to valid columns to keep the reduction converged.
    const unsigned part = 2u * (lane % kGroup) + lane / kGroup;
    const unsigned fragment = kSeparate || lane < kColumns ? part : kColumns;
    const bool live = kSeparate ? fragment < kColumns : lane <= kColumns;
    const unsigned column = (live ? fragment : lane % kColumns) * 16u;
    float mass = 0.0f;
    if constexpr (kSeparate) {
      mass = ops::load_shared_f32_if(rows + kLanes * 16u + lane * 4u, lane < kWarps);
    }
    float4 v = reduce(rows + (!kSeparate && lane == kMassLane ? kLanes : lane) * 16u);
    if constexpr (kSeparate) {
#pragma unroll
      for (int delta = 1; delta < kWarps; delta <<= 1) mass += ops::lane_xor(mass, delta);
    }

    const unsigned right = args.ctas - visit.to(args);
    if (ops::lane_any(visit.from != 0 || right != 0)) {
      const unsigned peers = others(args, visit.from) + others(args, right);
      void* joint = ops::gather_wide(args.joint, visit.head, kJoint);
      auto* p = static_cast<float*>(ops::gather_ptr(joint, column));
      int* count = args.arrivals + visit.head;
      ops::red_global_add_v4_f32(p, live ? v.x : 0.0f, live ? v.y : 0.0f, live ? v.z : 0.0f,
                                 live ? v.w : 0.0f);
      auto* total = static_cast<float*>(joint) + Channels;
      if constexpr (kSeparate) {
        //: Only the first lane contributes mass. Other lanes add zero to
        //: their own columns so the reduction stays warp-uniform.
        ops::red_global_add_f32(lane == kMassLane ? total : p, lane == kMassLane ? mass : 0.0f);
      }
      //: The leader releases every contributing lane's reductions. Its acquire reaches
      //: all lanes before the last arrival reads the row. Earlier arrivals never wait.
      ops::warp_sync();
      const int old = ops::atom_global_add_acq_rel_if(count, 1, lane == 0, -1);
      ops::warp_sync();
      if (!ops::lane_any(old == static_cast<int>(peers))) return;
      unsigned words[4];
      ops::load_global_words<4>(p, words);
      if constexpr (kSeparate) {
        mass = __uint_as_float(ops::load_global_u32(reinterpret_cast<const unsigned*>(total)));
      }
      ops::warp_sync();
      ops::store_global_u128_if(p, make_uint4(0u, 0u, 0u, 0u), live);
      //: The first and last lanes clear the two scalar words together.
      if constexpr (kSeparate) ops::store_global_u32_if(total, 0u, lane == kLanes - 1);
      ops::store_global_u32_if(count, 0u, lane == 0);
      v = make_float4(__uint_as_float(words[0]), __uint_as_float(words[1]),
                      __uint_as_float(words[2]), __uint_as_float(words[3]));
    }

    //: All lanes take the same reciprocal path, including when the inverse is subnormal.
    const float joint_mass = ops::lane_broadcast(kSeparate ? mass : v.x, kMassLane);
    const float inverse = fsla::joint_inverse(joint_mass, args.eps);
    const uint2 pairs = make_uint2(fsla::joint_quotients(v.x, v.y, inverse),
                                   fsla::joint_quotients(v.z, v.w, inverse));
    void* out = ops::gather_wide(args.out, visit.head, args.channels * 2u);
    ops::store_global_u64_if(ops::gather_ptr(out, 8u * fragment), pairs,
                             fragment * 4u < args.channels);
  }
};

}  // namespace fsla::decode::blackwell
