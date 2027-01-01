// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Projection pullback ownership and lifetimes in docs/guides/blackwell/producer.md.
#pragma once

#include <type_traits>

#include "common/atoms/barrier.cuh"
#include "common/atoms/copy.cuh"
#include "common/atoms/math.cuh"
#include "common/atoms/memory.cuh"
#include "common/atoms/mma.cuh"
#include "common/atoms/tensor.cuh"
#include "common/atoms/warp.cuh"
#include "common/resource/credit.cuh"
#include "common/resource/stage.cuh"
#include "common/smem_layout.cuh"
#include "common/static_for.cuh"
#include "produce_prefill_backward/blackwell/launch.cuh"

namespace fsla::produce_prefill_backward::blackwell {

template <class Card, unsigned Columns>
struct ProjectionTile {
  using Layout = plan::ProduceLayout;
  static constexpr unsigned kRows = Layout::kBlockTokens, kColumns = Columns;
  static constexpr unsigned kK = Layout::kStageK, kStep = Layout::kStepK;
  static constexpr unsigned kLanes = ops::kBallotLanes;
  static constexpr unsigned kWorkers = kRows / kLanes;
  static constexpr unsigned kIssue = kWorkers, kSupply = kIssue + 1;
  static constexpr unsigned kThreads = (kSupply + 1) * kLanes;
  //: FIXED by the 128-byte swizzle, eight 16-byte vectors in each of eight rows.
  static constexpr unsigned kVector = sizeof(uint4), kLine = Layout::kLineBytes;
  static constexpr unsigned kGroups = kLine / kVector, kPeriod = kGroups * kLine;
  static constexpr unsigned kOperand = kRows * kLine, kPair = kOperand + kColumns * kLine;
  static constexpr unsigned kWords = kVector / sizeof(float);
  static constexpr unsigned kStride = kLanes / kGroups;
  static_assert((kColumns == kK || kColumns == 2 * kK) && kLanes * sizeof(float) == kLine);

  struct Completion {
    std::uint64_t issued, done;
    unsigned tensor;
  };

  struct Control;
  struct Pairs;
  //: Deduct alignment slack, two one-shot barriers and the tensor base.
  //: Each stage then costs one pair, its copy credit and its converter barrier.
  static constexpr unsigned kSlack = kPeriod / kVector - 1;
  using Envelope = SmemLayout<Card, 2, Reserved<Pairs, uint4, kSlack>, One<Control, Completion>>;
  static constexpr unsigned kDepth =
      Envelope::kSpare / (kPair + sizeof(resource::Credit) + sizeof(std::uint64_t));

  struct Edges {
    resource::Credit copy[kDepth];
    std::uint64_t converted[kDepth];
    Completion completion;
  };

  using Tiles = SmemLayout<Card, 2, One<Control, Edges>,
                           Reserved<Pairs, uint4, kDepth * kPair / kVector + kSlack>>;

  unsigned row, column;
  ops::SmemAddr base;

  __device__ __forceinline__ static unsigned line(unsigned row, unsigned group) {
    return row * kLine + (group ^ (row % kGroups)) * kVector;
  }

  //: @region supply
  template <bool Route, bool Packed = false>
  __device__ __forceinline__ void supply(const Hidden& a, Edges& e, resource::Visit<kDepth>& cursor,
                                         bool leader) const {
    const auto* weights = Route ? &a.route : &a.value;
    const unsigned count = Route ? a.route_stages : a.value_stages;
#pragma unroll 1
    for (unsigned j = 0; j < count; ++j) {
      auto& slot = e.copy[cursor.stage()];
      const auto address = base + cursor.stage() * kPair;
      const auto ready = ops::smem_addr(&slot.ready);
      slot.reserve(cursor.parity());
      ops::mbar_expect_bytes_if(ready, ops::ByteCount{Route || Packed ? kPair : kOperand}, leader);
      if constexpr (Route) ops::stage_box_3d_if(address, &a.z, j * kK, row, 0, ready, leader);
      if constexpr (!Route && Packed)
        ops::stage_box_3d_if(address, &a.packed_values, j * kK, row, 0, ready, leader);
      static_for<kColumns / kK>([&](auto i) {
        ops::stage_box_3d_if(address + kOperand + i * kK * kLine, weights, column + i * kK, j * kK,
                             0, ready, leader);
      });
      cursor.advance();
    }
  }

  //: @region weight_supply
  template <bool Packed>
  __device__ __forceinline__ void supply(const Weight& a, Edges& e, bool route, bool leader,
                                         unsigned offset, unsigned count) const {
    resource::Visit<kDepth> cursor;
#pragma unroll 1
    for (unsigned j = 0; j < count; ++j) {
      const unsigned flat = a.first_tile + offset + j;
      const unsigned batch = a.sequence_tiles.quotient(flat);
      const unsigned token = (flat - batch * a.sequence_tiles.size) * kK;
      auto& slot = e.copy[cursor.stage()];
      const auto address = base + cursor.stage() * kPair;
      const auto ready = ops::smem_addr(&slot.ready);
      slot.reserve(cursor.parity());
      ops::mbar_expect_bytes_if(ready, ops::ByteCount{route || Packed ? kPair : kPair - kOperand},
                                leader);
      static_for<kRows / kK>([&](auto i) {
        const auto* map = &a.z;
        const unsigned local = j + offset;
        if constexpr (Packed) {
          if (!route) {
            map = &a.packed_values;
          }
        }
        ops::stage_box_3d_if(address + i * kK * kLine, map, row + i * kK, local * kK, 0, ready,
                             leader && (route || Packed));
      });
      static_for<kColumns / kK>([&](auto i) {
        ops::stage_box_3d_if(address + kOperand + i * kK * kLine, &a.x, column + i * kK, token,
                             batch, ready, leader);
      });
      cursor.advance();
    }
  }

  //: @region issue
  template <bool Route, bool Parameter = false, bool Packed = false>
  __device__ __forceinline__ void issue(unsigned count, Edges& e, resource::Visit<kDepth>& cursor,
                                        bool leader, ops::TensorAddress result) const {
    constexpr auto instruction = Parameter ? ops::TensorInstruction::bf16_mn<kColumns>(kRows)
                                           : ops::TensorInstruction::bf16<kColumns>(kRows);
    constexpr unsigned kLines = kLine / kVector;
    resource::Visit<kDepth> values;
#pragma unroll 1
    for (unsigned j = 0; j < count; ++j) {
      auto& slot = e.copy[cursor.stage()];
      const unsigned start = ops::MatrixDescriptor::local_line(base + cursor.stage() * kPair);
      slot.acquire(cursor.parity());
      if constexpr (!Route && !Packed) {
        ops::mbar_wait_suspended(ops::smem_addr(&e.converted[values.stage()]), values.parity());
        values.advance();
      }
      static_for<kK / kStep>([&](auto i) {
        const auto left =
            Parameter
                ? ops::MatrixDescriptor::mn<kLine>(start + i * kStep * kLines, kK * kLines,
                                                   kGroups * kLines)
                : ops::MatrixDescriptor::k(start + i * kStep * sizeof(std::uint16_t) / kVector);
        const auto right = ops::MatrixDescriptor::mn<kLine>(
            start + kOperand / kVector + i * kStep * kLines, kK * kLines, kGroups * kLines);
        ops::tensor_mma_shared(result, left, right, instruction, (!Parameter && !Route) || j || i,
                               leader);
      });
      ops::commit_tensor(ops::smem_addr(&slot.free), leader);
      cursor.advance();
    }
  }

  template <int Words>
  __device__ __forceinline__ static uint4 load(const float* src, unsigned valid) {
    if constexpr (Words == kWords) {
      return ops::load_global_vector_if(src, valid != 0);
    } else {
      const auto* p = reinterpret_cast<const unsigned*>(src);
      const auto* second = valid > 2 ? p + 2 : p;
      return {ops::load_global_u32_if(p, valid > 0, 0),
              ops::load_global_u32_if(p + 1, valid > 0, 0),
              ops::load_global_u32_if(second, valid > 2, 0),
              ops::load_global_u32_if(second + 1, valid > 2, 0)};
    }
  }

  __device__ __forceinline__ static uint2 pack(uint4 v) {
    return {ops::pack_bf16x2(__uint_as_float(v.x), __uint_as_float(v.y)),
            ops::pack_bf16x2(__uint_as_float(v.z), __uint_as_float(v.w))};
  }

  //: @region convert
  template <int Words, class Input>
  __device__ __forceinline__ void convert(const Input& a, Edges& e, unsigned warp, unsigned lane,
                                          unsigned offset, unsigned steps) const {
    using Ring = resource::Stages<kDepth>;
    constexpr unsigned kRuns = kK / kWords;
    constexpr unsigned kRowsPerLoad = kLanes / kRuns;
    const unsigned first = warp * kLanes + lane / kRuns;
    const unsigned group = lane % kRuns;
    constexpr bool kParameter = std::is_same_v<Input, Weight>;
    unsigned count, skipped, origin, channel;
    bool present;
    if constexpr (kParameter) {
      count = steps;
      skipped = 0;
      origin = (a.first_tile + offset) * kK + first % kK;
      channel = row + first / kK * kK;
      present = true;
    } else {
      count = a.value_stages;
      skipped = a.route_stages;
      present = row + first < a.rows;
      origin = present ? a.first + row + first : 0;
      channel = 0;
    }
    const auto* rows = ops::pin_address(a.dv + std::int64_t{origin} * a.values);
    uint4 raw[kRuns];
    auto fetch = [&](unsigned j) {
      const unsigned start = channel + (kParameter ? 0 : j * kK) + group * kWords;
      const unsigned valid = present && start < a.values ? a.values - start : 0;
      const auto* src =
          rows + (kParameter ? std::int64_t{j * kK} * a.values : 0) + (valid ? start : 0);
      static_for<kRuns>([&](auto i) {
        const auto offset = std::int64_t{i * kRowsPerLoad} * a.values;
        raw[i] = load<Words>(src + offset, valid);
      });
    };

    fetch(0);
    resource::Visit<kDepth> values;
#pragma unroll 1
    for (unsigned j = 0; j < count; ++j) {
      const unsigned visit = skipped + j;
      uint2 data[kRuns];
      static_for<kRuns>([&](auto i) { data[i] = pack(raw[i]); });
      if (j + 1 < count) fetch(j + 1);
      //: Join only after all routing issues. Otherwise a skipped lap can have the same parity.
      if constexpr (!kParameter)
        if (!j) ops::mbar_wait_suspended(ops::smem_addr(&e.completion.issued), 0);
      e.copy[Ring::stage(visit)].reserve(Ring::parity(visit));
      const auto address = base + Ring::stage(visit) * kPair;
      static_for<kRuns>([&](auto i) {
        const unsigned at = line(first + i * kRowsPerLoad, group / 2) + (group % 2) * sizeof(uint2);
        ops::store_shared_u64_if(address + at, data[i].x, data[i].y, true);
      });
      ops::async_fence();
      ops::warp_sync();
      ops::mbar_arrive_if(ops::smem_addr(&e.converted[values.stage()]), lane == 0);
      values.advance();
    }
  }

  __device__ __forceinline__ static unsigned add(unsigned a, unsigned b) {
    return __float_as_uint(__uint_as_float(a) + __uint_as_float(b));
  }

  template <int Words>
  __device__ __forceinline__ static void accumulate(float* dst, uint4 old, uint4 delta, bool live) {
    const uint4 sum{add(old.x, delta.x), add(old.y, delta.y), add(old.z, delta.z),
                    add(old.w, delta.w)};
    if constexpr (Words == kWords) {
      ops::store_global_u128_if(dst, sum, live);
    } else {
      ops::store_global_u32_if(dst, sum.x, live);
      ops::store_global_u32_if(dst + 1, sum.y, live);
      ops::store_global_u32_if(dst + 2, sum.z, live);
      ops::store_global_u32_if(dst + 3, sum.w, live);
    }
  }

  //: @region drain
  template <int Words>
  __device__ __forceinline__ void drain(float* batch_base, bool present, bool additive,
                                        unsigned token, unsigned logical, unsigned hidden, Edges& e,
                                        unsigned tensor, unsigned warp, unsigned lane) const {
    const unsigned group = lane % kGroups;
    const unsigned u = lane / kGroups;
    const ops::TensorAddress source{tensor + ((warp * kLanes) << 16)};
    //: After the last MMA, the first A operand becomes four warp-private relayout pages.
    const auto page = base + warp * kLanes * kLine;
    //: FIXED by the pair of independent destination reads per row, before either tensor load.
    constexpr unsigned kBatch = 2;
    constexpr unsigned kWidth = kBatch * kLanes;
    static_assert(kColumns % kWidth == 0);
#pragma unroll 1
    for (unsigned j = 0; j < kColumns; j += kWidth) {
      uint4 old[kBatch][kGroups];
      float* dest[kBatch][kGroups];
      static_for<kBatch>([&](auto b) {
        const unsigned col = column + j + b * kLanes + group * kWords;
        const bool valid = present && col < hidden;
        static_for<kGroups>([&](auto i) {
          const unsigned t = token + u + i * kStride;
          const bool live = valid && t < logical;
          dest[b][i] = batch_base + (live ? std::int64_t{t} * hidden + col : 0);
          old[b][i] = load<Words>(dest[b][i], live && additive ? kWords : 0);
        });
      });

      if (!j) {
        ops::mbar_wait_suspended(ops::smem_addr(&e.completion.done), 0);
        ops::after_tensor_handoff();
      }
      static_for<kBatch>([&](auto b) {
        const unsigned col = column + j + b * kLanes + group * kWords;
        const bool valid = present && col < hidden;
        const auto fragment = ops::read_tensor_words(source + j + b * kLanes);
        ops::tensor_reads_done();
        static_for<kGroups>([&](auto i) {
          constexpr int k = decltype(i)::value * kWords;
          const auto& v = fragment.values;
          ops::store_shared_u128_if(page + line(lane, i), {v[k], v[k + 1], v[k + 2], v[k + 3]},
                                    true);
        });
        ops::warp_sync();
        uint4 result[kGroups];
        static_for<kGroups>([&](auto i) {
          result[i] = ops::load_shared_u128(page + line(u + i * kStride, group));
        });
        ops::warp_sync();
        static_for<kGroups>([&](auto i) {
          accumulate<Words>(dest[b][i], old[b][i], result[i],
                            valid && token + u + i * kStride < logical);
        });
      });
    }
    ops::before_tensor_handoff();
  }

  //: @region entry
  template <int Words, bool Packed = false, class Input>
  __device__ __forceinline__ static void run(const Input& a) {
    static_assert(Words == 1 || Words == kWords);
    auto& e = *Tiles::template get<Control>();
    const unsigned thread = threadIdx.x;
    const unsigned warp = ops::warp_uniform(thread / kLanes);
    const unsigned lane = thread % kLanes;
    constexpr bool kParameter = std::is_same_v<Input, Weight>;
    const unsigned tile_row = a.columns.quotient(blockIdx.x);
    unsigned row = tile_row;
    bool route = false;
    unsigned slice = 0, offset = 0, steps = 0;
    if constexpr (kParameter) {
      const unsigned boundary = a.route_tiles * a.route_slices;
      route = tile_row < boundary;
      row = route ? tile_row : tile_row - boundary;
      const RowDivisor rows = route ? a.routing_tiles : a.value_tiles;
      slice = rows.quotient(row);
      row -= slice * rows.size;
      const unsigned base = route ? a.route_slice_tiles : a.slice_tiles;
      const unsigned extra = route ? a.route_extra_tiles : a.extra_tiles;
      offset = slice * base + (slice < extra ? slice : extra);
      steps = base + (slice < extra);
    }
    const auto start = ops::smem_addr(Tiles::template get<Pairs>());
    const ProjectionTile tile{row * kRows, (blockIdx.x - tile_row * a.columns.size) * kColumns,
                              (start + kPeriod - 1) & ~(kPeriod - 1)};
    const bool issues = warp == kIssue;
    if (issues) ops::reserve_tensor<kColumns>(ops::smem_addr(&e.completion.tensor));
    if (thread < kDepth) {
      e.copy[thread].initialize(1, 1);
      ops::mbar_init(ops::smem_addr(&e.converted[thread]), kWorkers);
    }
    if (!thread) {
      ops::mbar_init(ops::smem_addr(&e.completion.issued), 1);
      ops::mbar_init(ops::smem_addr(&e.completion.done), 1);
    }
    ops::async_fence();
    ops::rendezvous();

    const unsigned tensor = e.completion.tensor;
    resource::Visit<kDepth> cursor;
    if (warp == kSupply) {
      const bool leader = ops::elect_issuer();
      if constexpr (kParameter)
        tile.supply<Packed>(a, e, route, leader, offset, steps);
      else {
        tile.supply<true>(a, e, cursor, leader);
        tile.supply<false, Packed>(a, e, cursor, leader);
      }
    } else if (issues) {
      const bool leader = ops::elect_issuer();
      if constexpr (kParameter) {
        if (route)
          tile.issue<true, true>(steps, e, cursor, leader, {tensor});
        else
          tile.issue<false, true, Packed>(steps, e, cursor, leader, {tensor});
      } else {
        tile.issue<true>(a.route_stages, e, cursor, leader, {tensor});
        if constexpr (!Packed) ops::mbar_arrive_if(ops::smem_addr(&e.completion.issued), leader);
        tile.issue<false, false, Packed>(a.value_stages, e, cursor, leader, {tensor});
      }
      ops::commit_tensor(ops::smem_addr(&e.completion.done), leader);
    } else {
      const unsigned first = tile.row + warp * kLanes;
      if constexpr (kParameter) {
        if constexpr (!Packed)
          if (!route) tile.convert<Words>(a, e, warp, lane, offset, steps);
        float* dst = route ? a.route : a.value;
        const unsigned rows = route ? a.routed : a.values;
        if (slice) {
          auto* partial = route ? a.route_partials : a.value_partials;
          const auto words = std::int64_t{rows} * a.hidden;
          dst = partial + (slice - 1) * words;
        }
        tile.drain<Words>(dst, true, slice == 0, first, rows, a.hidden, e, tensor, warp, lane);
      } else {
        if constexpr (!Packed) tile.convert<Words>(a, e, warp, lane, 0, 0);
        const unsigned batch = a.sequence.quotient(a.first + first);
        const unsigned token = a.first + first - batch * a.sequence.size;
        auto* dst = ops::pin_address(a.dx + (first < a.rows ? batch * a.batch_stride : 0));
        tile.drain<Words>(dst, first < a.rows, true, token, a.logical, a.hidden, e, tensor, warp,
                          lane);
      }
    }
    ops::rendezvous();
    if (issues) ops::release_tensor<kColumns>(tensor);
  }
};

}  // namespace fsla::produce_prefill_backward::blackwell
