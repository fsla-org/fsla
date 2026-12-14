#pragma once

// THE CARD'S FACTS at the compiling target: the rows `common/hardware.cuh` generates from the registry's device parts
// (hardware/parts/device/), the compiling architecture and its row. see docs/specs/kernels/families.md

#include <cuda_runtime.h>

#include "common/hardware.cuh"

namespace fsla {
namespace arch {

#ifdef __CUDA_ARCH__
constexpr int kArch = __CUDA_ARCH__;
#else
//: THE COMPILING TARGET in the host pass, which compiles no kernel: the first built architecture (`kBuiltCc`)
constexpr int kArch = kBuiltCc[0];
#endif

//: A BUILT FAMILY'S ARCHITECTURE: every other is refused by name, here and nowhere else
static_assert(tabulated(kArch),
              "no device part states this architecture: build for one a part states (--//:archs)");

constexpr Caps kCaps = caps_of(kArch);

}  // namespace arch
}  // namespace fsla
