// the runtime half of the closed-world arch rule (R4): docs/specs/kernels/families.md

#include "common/arch_runtime.cuh"
#include "common/select.cuh"

namespace fsla {

//: Admit the operand's card even when the calling thread has a different device selected.
int check_arch_table(const Tensor& operand, const char* name) {
  STD_TORCH_CHECK(operand.is_cuda(), name, " must be CUDA");
  return card_of(operand.get_device_index()).device;
}

}  // namespace fsla
