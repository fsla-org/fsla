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

#include "carry/api.cuh"
#include "carry_plan/api.cuh"
#include "decode/api.cuh"
#include "produce/api.cuh"
#include "common/arch_runtime.cuh"
#include "common/build_stamp.cuh"
#include "common/select.cuh"
#include "common/torch_seam.cuh"
#include "intra/api.cuh"
#include "readout/api.cuh"
#include "src/common/plan/plan_api.cuh"

using fsla::check_arch_table;
using fsla::Tensor;

namespace {

//: A DEVICE'S CARD (`common/select.cuh`): its compute capability and its family's name (`kFamilyNames`, generated from the one
//: list the `Family` enum is)
std::tuple<int64_t, std::string> device_card_op(int64_t device) {
  const fsla::Card& c = fsla::card_of(static_cast<int>(device));
  return {c.cc, fsla::arch::kFamilyNames[static_cast<int>(c.traits.family)]};
}

}  // namespace

STABLE_TORCH_LIBRARY(fsla, m) {
  // ---- the device's card and the stamps -------------------
  m.def("device_card(int device) -> (int, str)");
  m.def("csrc_build_stamp() -> int");

  m.def(
      "carry(Tensor(c!) num, Tensor(d!) den, Tensor(a!) workspace, Tensor density, Tensor[] masks, "
      "int[] slots, Tensor[] read, "
      "Tensor[] write, Tensor write_factor, Tensor read_factor, Tensor values, "
      "Tensor(b)? state_in, Tensor(b!)? state_out, "
      "int[] descriptor, bool planned) -> ()");
  m.def(
      "carry_plan(Tensor(a!) workspace, Tensor density, Tensor[] masks, int[] slots, int[] widths, "
      "int read_terms, int writers, int tokens, int channels, int[] descriptor) -> ()");

  m.def(
      "produce(Tensor x, Tensor route_W, Tensor? route_bias, Tensor gain_bias, Tensor v_W, "
      "Tensor[] digits, Tensor[] scales, Tensor[] masks, Tensor(a!) values, Tensor(b!) density, "
      "Tensor(c!) counts, Tensor[] lo, Tensor(d!)? gains, int[] widths, int[] codes, "
      "int[] gain_slots, int[] descriptor, str profile) -> ()");

  // ---- the planner: the descriptors (host only) ------------
  m.def("fsla_carry_arms() -> int[][]");
  m.def("fsla_produce_arms() -> int[][]");
  m.def("fsla_carry_plan_arms() -> int[][]");
  m.def("fsla_readout_arms() -> int[][]");
  m.def("readout(Tensor num, Tensor den, Tensor(a!) y, float eps, int[] descriptor) -> ()");
  m.def("fsla_intra_arms() -> int[][]");
  m.def(
      "intra(Tensor(a!) num, Tensor(b!) den, Tensor[] read, Tensor[] write, Tensor write_factor, "
      "Tensor read_factor, Tensor values, int[] descriptor, bool dependent) -> ()");
  m.def("fsla_decode_arms() -> int[][]");
  m.def(
      "decode(Tensor(a!) out, Tensor(b!) state, Tensor(c!) joint, Tensor(d!) arrivals, Tensor[] read, "
      "Tensor[] write, Tensor[] read_scale, Tensor[] write_scale, Tensor values, float eps, int ctas, "
      "int[] descriptor, bool dependent) -> ()");
  m.def("fsla_call_facts(str kernel) -> str");
  m.def("fsla_descriptor(str kernel, int device, int[] call, str serving) -> int[]");
  m.def("fsla_owed_kernels(str kernel, int device, int[] call, str serving) -> str");
  m.def("fsla_prefill_window(int device) -> int");
  m.def(
      "carry_plan_bytes(int device, int[] widths, int[] masked, int read_terms, int writers, int tokens) -> int");
  m.def(
      "fsla_step_bytes(int device, int[] widths, int[] masked, int read_terms, int writers, int channels, int tokens) -> int[]");
  m.def(
      "fsla_step_policy(int device, int[] widths, int[] masked, int read_terms, int writers, int channels, int batch, "
      "int length, int limit) -> int[]");
  m.def(
      "fsla_segment_plan(int length, int max_tokens, int max_heads, int batch, int heads, "
      "int window) -> int[]");
}

STABLE_TORCH_LIBRARY_IMPL(fsla, CompositeExplicitAutograd, m) {
  m.impl("device_card", TORCH_BOX(&device_card_op));
  m.impl("carry", TORCH_BOX(&fsla::carry::run));
  m.impl("carry_plan", TORCH_BOX(&fsla::carry_plan::run));
  m.impl("fsla_carry_arms", TORCH_BOX(&fsla::carry::arms));
  m.impl("produce", TORCH_BOX(&fsla::produce::run));
  m.impl("fsla_produce_arms", TORCH_BOX(&fsla::produce::arms));
  m.impl("fsla_carry_plan_arms", TORCH_BOX(&fsla::carry_plan::arms));
  m.impl("fsla_intra_arms", TORCH_BOX(&fsla::intra::arms));
  m.impl("intra", TORCH_BOX(&fsla::intra::run));
  m.impl("fsla_decode_arms", TORCH_BOX(&fsla::decode::arms));
  m.impl("decode", TORCH_BOX(&fsla::decode::run));
  m.impl("fsla_readout_arms", TORCH_BOX(&fsla::readout::arms));
  m.impl("readout", TORCH_BOX(&fsla::readout::run));
  m.impl("fsla_call_facts", TORCH_BOX(&fsla::plan::fsla_call_facts));
  m.impl("fsla_descriptor", TORCH_BOX(&fsla::plan::fsla_descriptor));
  m.impl("fsla_owed_kernels", TORCH_BOX(&fsla::plan::fsla_owed_kernels));
  m.impl("fsla_prefill_window", TORCH_BOX(&fsla::plan::fsla_prefill_window));
  m.impl("carry_plan_bytes", TORCH_BOX(&fsla::plan::carry_plan_bytes));
  m.impl("fsla_step_bytes", TORCH_BOX(&fsla::plan::fsla_step_bytes));
  m.impl("fsla_step_policy", TORCH_BOX(&fsla::plan::fsla_step_policy));
  m.impl("fsla_segment_plan", TORCH_BOX(&fsla::plan::fsla_segment_plan));

  m.impl("csrc_build_stamp", TORCH_BOX(&fsla::csrc_build_stamp));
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
