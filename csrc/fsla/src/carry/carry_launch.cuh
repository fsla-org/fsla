// THE CARRY, its launch on the host -- docs/specs/kernels/carry.md#launch-shape
// The shared bytes a CTA takes, and the launch of the kernel compiled for the call's arm, declared here and defined by each arm's unit (carry_arm.cuh).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "carry/carry_kernel.cuh"
#include "common/select.cuh"

namespace fsla {
namespace carry {
namespace detail {

//: The dynamic remainder after this arm's fixed tiles, including cursor storage in stamped arms.
template <class Bt, int LEVELS, int SHARE, int WINDOW, int STAMP>
constexpr int reserved_bytes() {
  return static_cast<int>(CarrySmem<Bt, LEVELS, SHARE, WINDOW, STAMP>::kBytes);
}

}  // namespace detail

namespace host {

//: THE LAUNCH of the carry's arm on `card`: `ctas` CTAs, dependent on the planning launch before it on `stream` (programmatic dependent launch), defined by
//: the arm's unit (carry_arm.cuh)
template <int LEVELS, int SHARE, int WINDOW, int STATE, int STAMP>
cudaError_t launch_arm(const Card& card, const detail::Args& a, int ctas, cudaStream_t stream);

}  // namespace host
}  // namespace carry
}  // namespace fsla
