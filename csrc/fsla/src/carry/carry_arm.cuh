// THE CARRY'S ARM -- docs/specs/kernels/carry.md
// The arm family's header (csrc/fsla/src/carry/arms.bzl): the kernel at a compiled (levels, share, window, state) and its launch, one instantiation an arm,
// defined by the macro the generated unit calls under the arm's selection guard (docs/guides/build-graph.md#arms).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "carry/carry_kernel.cuh"
#include "carry/carry_launch.cuh"
#include "common/select.cuh"
#include "common/stamp_rows.cuh"

namespace fsla {
namespace carry {
namespace host {

template <int LEVELS, int SHARE, int WINDOW, int STATE>
cudaError_t launch_arm(const Card& card, const detail::Args& a, int ctas, cudaStream_t stream) {
  cudaError_t done = cudaErrorInvalidDeviceFunction;
  build_switch(card, [&](auto b) {
    constexpr ::fsla::arch::Build kB = decltype(b)::build;
    if constexpr (in_image(kB)) {
      using Bt = ::fsla::arch::BuildTag<kB>;
      const auto kernel = detail::carry_cta_kernel<Bt, LEVELS, SHARE, WINDOW, STATE>;
      const int bytes = detail::reserved_bytes<Bt>();
      done = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      if (done != cudaSuccess) return;
      if (!stamp_rows::bind(stream, "carry_cta_kernel", dim3(static_cast<unsigned>(ctas)), detail::kThreads,
                            detail::kStampCap))
        return;
      //: the carry launches dependent on the planning launch: its prologue runs under it, its wait in the kernel (`dependency_wait`)
      cudaLaunchAttribute attribute{};
      attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attribute.val.programmaticStreamSerializationAllowed = 1;
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(static_cast<unsigned>(ctas));
      config.blockDim = dim3(detail::kThreads);
      config.dynamicSmemBytes = static_cast<std::size_t>(bytes);
      config.stream = stream;
      config.attrs = &attribute;
      config.numAttrs = 1;
      done = cudaLaunchKernelEx(&config, kernel, a);
    }
  });
  return done;
}

}  // namespace host
}  // namespace carry
}  // namespace fsla

#define FSLA_CARRY_ARM_DEFINE(I, LEVELS, SHARE, WINDOW, STATE)                                 \
  template cudaError_t fsla::carry::host::launch_arm<LEVELS, SHARE, WINDOW, STATE>(            \
      const ::fsla::Card&, const ::fsla::carry::detail::Args&, int, cudaStream_t);
