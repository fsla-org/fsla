// THE EXTENSION'S OPERATOR REGISTRATION -- the only TU that registers with torch (host-only, so a `.cpp` rather than
// recompiled per `-gencode` in a `.cu`). Through torch's STABLE ABI: every entry is an operator in the `fsla` namespace
// (`torch.ops.fsla.<entry>`), declared by schema and implemented by a boxed function, so the binary depends on torch's
// stable C shim and never on its C++ ABI. The module object `fsla_cu13._C` is only the handle an import loads the library by.
// Full entry inventory, the schemas and the VMM owner's handle protocol: see docs/specs/build/stable-abi.md

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <torch/csrc/stable/library.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include "common/arch_runtime.cuh"
#include "common/build_stamp.cuh"
#include "common/l2_grain.cuh"
#include "common/select.cuh"
#include "common/torch_seam.cuh"
#include "plan/prefill_launch.h"
#include "src/carry/carry.cuh"
#include "src/carry_plan/carry_plan.cuh"
#include "src/common/plan/plan_api.cuh"

using fsla::check_arch_table;
using fsla::Tensor;

namespace {

//: A DEVICE'S CARD (`common/select.cuh`): its compute capability, its family's name (`kFamilyNames`, generated from
//: the one list the `Family` enum is) and W, the window the planner's matcher derives from the device's facts (`plan::prefill_window`)
std::tuple<int64_t, std::string, int64_t> device_card_op(int64_t device) {
  const fsla::Card& c = fsla::card_of(static_cast<int>(device));
  fsla::plan::PrefillDescriptor facts;
  facts.assign("cc", fsla::plan::Interval{c.cc, c.cc});
  return {c.cc, fsla::arch::kFamilyNames[static_cast<int>(c.traits.family)],
          fsla::plan::prefill_window(facts)};
}

}  // namespace

STABLE_TORCH_LIBRARY(fsla, m) {
  // ---- the device's card and the stamps -------------------
  m.def("device_card(int device) -> (int, str, int)");
  m.def("csrc_build_stamp() -> int");
  m.def("sm_clock_ghz(int spin_cycles=20000000) -> float");
  m.def("l2_fetch_grain(int device) -> int");
  m.def("set_l2_fetch_grain(int bytes, int device) -> ()");

  // ---- the carry's planning launch -------------------------------------------
  m.def(
      "carry_plan(Tensor[] masks, int[] slots, int[] widths, int[] heads, int tokens, int inner, "
      "int dv, int writers, Tensor density, Tensor(a!) workspace, int[] descriptor) -> ()");
  m.def("fsla_carry_plan_arms() -> int[][]");

  // ---- the carry: the planning launch, then the carry dependent on it ------------------------------------------
  m.def(
      "carry(Tensor[] masks, int[] slots, Tensor[] read_rows, Tensor[] write_rows, "
      "Tensor[] write_scales, int[] widths, Tensor values, Tensor density, int inner, int[] order, Tensor? state_in, "
      "Tensor(d!)? state_out, Tensor(a!) workspace, Tensor(b!) num, Tensor(c!) den, int[] descriptor, "
      "Tensor(e!)? dump) -> ()");
  m.def(
      "carry_launch(Tensor[] masks, int[] slots, Tensor[] read_rows, Tensor[] write_rows, "
      "Tensor[] write_scales, int[] widths, Tensor values, Tensor density, int inner, int[] order, Tensor? state_in, "
      "Tensor(d!)? state_out, Tensor(a!) workspace, Tensor(b!) num, Tensor(c!) den, int[] descriptor, "
      "Tensor(e!)? dump) -> ()");
  m.def("fsla_carry_arms() -> int[][]");

  // ---- the planner: the descriptors, the segments, the steps' bytes and the launch queries (host only) ------------
  m.def("carry_plan_bytes(int[] widths, int[] masked, int[] heads, int tokens, int device) -> int");
  m.def("fsla_decode_launch(int[] descriptor, int device) -> int[]");
  m.def("fsla_call_facts(str kernel) -> str");
  m.def("fsla_descriptor(str kernel, int device, int[] call, str serving) -> int[]");
  m.def("fsla_owed_kernels(str kernel, int device, int[] call, str serving) -> str");
  m.def(
      "fsla_segment_plan(int length, int max_tokens, int max_heads, int batch, int heads, "
      "int device) -> int[]");
  m.def(
      "fsla_step_bytes(int[] widths, int[] masked, int[] heads, int value_width, int tokens, "
      "int device) -> int[]");
  m.def(
      "fsla_step_policy(int[] widths, int[] masked, int[] heads, int value_width, int limit, "
      "int device) -> int[]");
}

STABLE_TORCH_LIBRARY_IMPL(fsla, CompositeExplicitAutograd, m) {
  m.impl("device_card", TORCH_BOX(&device_card_op));
  m.impl("carry_plan_bytes", TORCH_BOX(&fsla::plan::carry_plan_bytes));
  m.impl("fsla_decode_launch", TORCH_BOX(&fsla::plan::fsla_decode_launch));
  m.impl("fsla_call_facts", TORCH_BOX(&fsla::plan::fsla_call_facts));
  m.impl("fsla_descriptor", TORCH_BOX(&fsla::plan::fsla_descriptor));
  m.impl("fsla_owed_kernels", TORCH_BOX(&fsla::plan::fsla_owed_kernels));
  m.impl("fsla_segment_plan", TORCH_BOX(&fsla::plan::fsla_segment_plan));
  m.impl("fsla_step_bytes", TORCH_BOX(&fsla::plan::fsla_step_bytes));
  m.impl("fsla_step_policy", TORCH_BOX(&fsla::plan::fsla_step_policy));

  m.impl("csrc_build_stamp", TORCH_BOX(&fsla::csrc_build_stamp));
  m.impl("sm_clock_ghz", TORCH_BOX(&fsla::sm_clock_ghz));
  m.impl("l2_fetch_grain", TORCH_BOX(&fsla::l2_fetch_grain));
  m.impl("set_l2_fetch_grain", TORCH_BOX(&fsla::set_l2_fetch_grain));
  m.impl("carry_plan", TORCH_BOX(&fsla::carry_plan::carry_plan));
  m.impl("fsla_carry_plan_arms", TORCH_BOX(&fsla::carry_plan::fsla_carry_plan_arms));
  m.impl("carry", TORCH_BOX(&fsla::carry::carry));
  m.impl("carry_launch", TORCH_BOX(&fsla::carry::carry_launch));
  m.impl("fsla_carry_arms", TORCH_BOX(&fsla::carry::fsla_carry_arms));
}

// THE MODULE OBJECT: importing `fsla_cu13._C` loads this library, whose static registrations above run on load. The module
// itself carries nothing, so it is built against Python's limited API and one binary serves every CPython from the
// limited API's floor (3.10, torch's build flag) on.
extern "C" PyObject* PyInit__C(void) {
  static PyModuleDef module = {PyModuleDef_HEAD_INIT,
                               "_C",
                               "fsla's operators, registered as torch.ops.fsla",
                               -1,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr,
                               nullptr};
  return PyModule_Create(&module);
}
