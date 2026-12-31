// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The Blackwell decode CTA and its launch (docs/specs/kernels/decode/blackwell.md).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "common/atoms/address.cuh"
#include "common/resource/stage.cuh"
#include "common/select.cuh"
#include "common/smem_layout.cuh"
#include "decode/blackwell/join.cuh"
#include "decode/blackwell/launch.cuh"
#include "decode/blackwell/lists.cuh"
#include "decode/blackwell/walk.cuh"

namespace fsla::decode::blackwell {

struct Staging;

//: The CTA's shared memory: the token's tables, the warps' sums and the walkers' slots, all of the card's budget.
template <class Bt>
using Tiles = SmemLayout<Bt, 1, Rest<Staging, std::uint8_t>>;

//: FIXED by the spec: a CTA's next visit is staged under the one before it.
inline constexpr int kTurns = 2;

//: The bytes of a visit's tables at a depth's widest call.
constexpr std::int64_t most_tables(int depth) {
  int bits[Layout::kMaxLevels]{};
  for (int at = 0; at < depth; ++at) bits[at] = Layout::kMostBits;
  return Tables::of(Placement::of(bits, depth), 1 + Layout::kMostTerms,
                    plan::kDecodeWidths[plan::kDecodeWidthCount - 1])
      .bytes;
}

template <int kCc, int Channels, int Depth, int Stamp>
__global__ __launch_bounds__(kThreads, 1) void decode_kernel(
    const __grid_constant__ Arguments args) {
  static_assert(Depth >= 1 && Depth <= Layout::kMaxLevels);
  static_assert(Channels % plan::kDecodeWidths[0] == 0 && Channels >= plan::kDecodeWidths[0]
                && Channels <= plan::kDecodeWidths[plan::kDecodeWidthCount - 1]);
  using Bt = arch::BuildTag<arch::Build{kCc}>;
  using W = Walk<Channels, Depth, Stamp>;
  static_assert(kTurns * most_tables(Depth) + W::kSums + kWarps * W::kRing
                    <= Tiles<Bt>::template kCount<Staging>,
                "the widest call's tables, lane sums and rings fit the staging tile");
  warpline::Cursor<stamps::kCapacity> trace;
  if constexpr (Stamp > 0) {
    trace = stamp_rows::warp_cursor<stamps::kCapacity>(blockIdx, gridDim, blockDim, threadIdx);
    trace.mark(warpline::id(warpline::kLaunchBegin, 0));
  }
  const unsigned thread = threadIdx.x;
  // RUN-TIME TILE Staging: TENANTS two visits' tables, lane sums and warp rings; DECIDED BY the call's widths, read terms and value width;
  // NOT COMPILE TIME BECAUSE the widths, the read terms and the value width are the call's.
  const ops::SmemAddr base = ops::smem_addr(Tiles<Bt>::template get<Staging>());
  using L = Lists<Channels, Depth, Stamp>;
  const Task task = args.tasks[thread / kLanes];
  Stretch stretch = Stretch::of(args, blockIdx.x);

  //: The first token's copies leave before the loop, so what the compiler lifts out of it runs under their trip.
  //: The cut and job selection use only the arguments. The first copy reads producer outputs.
  ops::dependency_wait();
  L::stage(args, base, task, thread, stretch.head);
  static_assert(kTurns >= 2, "the next token must land outside the current table");
  unsigned turn = 0;
#pragma unroll 1
  do {
    const Stretch next = stretch.next(args);
    const ops::SmemAddr table = base + turn * args.at.bytes;
    L::run(args, table, task, thread, stretch, trace);
    const unsigned following = resource::Stages<kTurns>::stage(turn + 1);
    if (next.left != 0) L::stage(args, base + following * args.at.bytes, task, thread, next.head);

    const ops::SmemAddr joined =
        ops::smem_addr(Tiles<Bt>::template get<Staging>() + kTurns * args.at.bytes);
    const Sums sums = W::run(args, table, joined + W::kSums, thread, stretch.head);
    using J = Join<Channels>;
    static_assert(kWarps * J::kRow <= W::kSums);
    J::publish(joined, thread, sums);
    if (ops::lane_any(thread < kLanes)) J::finish(args, stretch, joined, thread);
    //: Join::publish retires all readers of this table. The next mask barrier
    //: prevents reuse of the sums until warp zero has finished.
    turn = following;
    stretch = next;
  } while (stretch.left != 0);
  if constexpr (Stamp > 0) {
    trace.mark(warpline::id(warpline::kLaunchEnd, 0));
    trace.close();
  }
}

template <int Channels, int Depth, int Stamp>
cudaError_t launch(const Arguments& args, bool dependent, cudaStream_t stream) {
  using Bt = arch::BuildTag<arch::Build{arch::kArch}>;
  constexpr auto kernel = decode_kernel<arch::kArch, Channels, Depth, Stamp>;
  const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           static_cast<int>(Tiles<Bt>::kBytes));
  if (status != cudaSuccess) return status;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = dependent;
  cudaLaunchConfig_t config{};
  config.attrs = &attribute;
  config.numAttrs = 1;
  config.gridDim = dim3(args.ctas);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = Tiles<Bt>::kBytes;
  config.stream = stream;
  return stamp_rows::launch_kernel<Stamp, stamps::kCapacity>(config, kernel, "decode_kernel", args);
}

}  // namespace fsla::decode::blackwell

#define FSLA_DECODE_ARM_DEFINE(Index, Channels, Depth, Stamp)                  \
  template cudaError_t fsla::decode::blackwell::launch<Channels, Depth, Stamp>( \
      const fsla::decode::blackwell::Arguments&, bool, cudaStream_t);
