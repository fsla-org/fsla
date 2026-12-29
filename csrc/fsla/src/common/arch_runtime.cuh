// the closed-world arch rule's runtime half -- see docs/specs/kernels/families.md
#pragma once

#include "common/torch_seam.cuh"

namespace fsla {

int check_arch_table(const Tensor& operand, const char* name);

}  // namespace fsla
