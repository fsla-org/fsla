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
#include <vector>

#include "carry/api.cuh"
#include "carry_backward_plan/api.cuh"
#include "carry_backward_read/api.cuh"
#include "carry_backward_write/api.cuh"
#include "intra_backward/api.cuh"
#include "produce_prefill_backward/api.cuh"
#include "readout_backward/api.cuh"
#include "carry_plan/api.cuh"
#include "decode/api.cuh"
#include "produce_decode/api.cuh"
#include "produce_prefill/api.cuh"
#include "common/build_stamp.cuh"
#include "common/torch_seam.cuh"
#include "intra/api.cuh"
#include "readout/api.cuh"
#include "src/common/plan/plan_api.cuh"

using fsla::Tensor;

STABLE_TORCH_LIBRARY(fsla, m) {
  m.def("csrc_build_stamp() -> int");

  m.def(
      "carry_plan(Tensor(a!) workspace, Tensor density, Tensor[] masks, int[] slots, int[] widths, "
      "int read_terms, int writers, int tokens, int channels, int[] descriptor) -> ()");

  m.def(
      "produce_decode(Tensor x, Tensor route_W, Tensor? route_bias, Tensor gain_bias, Tensor v_W, "
      "Tensor(a!)[] digits, Tensor(b!)[] scales, Tensor(c!) values, int[] widths, int[] codes, "
      "int[] gain_slots, int[] descriptor) -> ()");
  m.def(
      "produce_prefill(Tensor x, Tensor route_W, Tensor? route_bias, Tensor gain_bias, Tensor v_W, "
      "Tensor(a!)[] digits, Tensor(b!)[] scales, Tensor(c!)[] masks, Tensor(d!) values, "
      "Tensor(e!) density, Tensor(f!) counts, Tensor(g!)[] lo, Tensor(h!)? gains, Tensor(i!)? maxima, "
      "int[] widths, int[] codes, int[] gain_slots, int[] descriptor) -> ()");

  m.def(
      "carry(Tensor(a!) num, Tensor(b!) den, Tensor(c!) workspace, Tensor density, "
      "Tensor[] masks, int[] slots, Tensor[] read, Tensor[] write, Tensor writer, Tensor reader, "
      "Tensor values, Tensor(d)? entry, Tensor(d!)? exit, int[] descriptor, bool prepared) -> ()");

  //: Backward entry schemas. The same descriptor check covers the layer and raw calls.
  m.def(
      "carry_backward_plan_bytes(int device, int[] masked, int[] widths, str consumer, int[] descriptor, int? allowance=None) -> int[]");
  m.def(
      "carry_backward_plan(Tensor(a!) workspace, Tensor density, Tensor[] masks, int[] slots, "
      "int[] widths, str consumer, int[] descriptor) -> ()");
  m.def("readout_backward_bytes(int device, int[] descriptor, int? allowance=None) -> int[]");
  m.def(
      "readout_backward(Tensor num, Tensor den, Tensor dy, Tensor(a!) dn, Tensor(b!) dd, "
      "Tensor(c!)? r, float eps, Tensor(d!) scratch, int[] descriptor) -> ()");
  m.def(
      "carry_backward_read_bytes(int device, int[] masked, int[] widths, int[] descriptor, int? allowance=None) -> int[]");
  m.def(
      "carry_backward_read(Tensor[] read, Tensor[] write, Tensor[] read_scale, Tensor[] write_scale, "
      "Tensor[] masks, int[] slots, int[] widths, Tensor density, Tensor values, Tensor dn, Tensor dd, "
      "Tensor(a!)[] d_read, Tensor(b!)? state, Tensor(c!) workspace, Tensor(d!) scratch, int[] descriptor) -> ()");
  m.def(
      "carry_backward_write_bytes(int device, int[] masked, int[] widths, int[] descriptor, int? allowance=None) -> int[]");
  m.def(
      "carry_backward_write(Tensor[] read, Tensor[] write, Tensor[] read_scale, Tensor[] write_scale, "
      "Tensor[] masks, int[] slots, int[] widths, Tensor density, Tensor values, Tensor dn, Tensor dd, "
      "Tensor(a!)[] d_write, Tensor(b!) d_values, Tensor(c!)? adjoint, Tensor(d!) workspace, Tensor(e!) scratch, int[] descriptor) -> ()");
  m.def(
      "intra_backward_bytes(int device, int[] masked, int[] widths, int[] descriptor, int? allowance=None) -> int[]");
  m.def(
      "intra_backward(Tensor[] read, Tensor[] write, Tensor[] read_scale, Tensor[] write_scale, "
      "Tensor[] masks, int[] slots, int[] widths, Tensor density, Tensor values, Tensor dy, Tensor r, Tensor dd, "
      "Tensor(a!)[] d_read, Tensor(b!)[] d_write, Tensor(c!) d_values, Tensor(d!) scratch, int[] descriptor) -> ()");
  m.def(
      "produce_prefill_backward_bytes(int device, int[] widths, int[] codes, int[] gain_slots, int[] descriptor, int? allowance=None) -> int[]");
  m.def(
      "produce_prefill_backward(Tensor x, Tensor route_W, Tensor? route_bias, Tensor gain_bias, Tensor v_W, "
      "Tensor[] read, Tensor[] write, Tensor[] read_scale, Tensor[] write_scale, Tensor[] masks, int[] slots, "
      "Tensor[] read_lo, Tensor[] write_lo, Tensor gains, Tensor maxima, Tensor[] d_read, Tensor[] d_write, "
      "Tensor d_values, Tensor(a!)? dx, Tensor(b!)? d_route_W, Tensor(c!)? d_route_bias, "
      "Tensor(d!)? d_gain_bias, Tensor(e!)? d_v_W, int[] widths, int[] codes, int[] gain_slots, "
      "Tensor(f!) scratch, int[] descriptor) -> ()");

  // ---- the planner: the descriptors (host only) ------------
  m.def("fsla_carry_arms() -> int[][]");
  m.def("fsla_produce_decode_arms() -> int[][]");
  m.def("fsla_produce_prefill_backward_arms() -> int[][]");
  m.def("fsla_produce_prefill_arms() -> int[][]");
  m.def("fsla_carry_backward_plan_arms() -> int[][]");
  m.def("fsla_carry_backward_read_arms() -> int[][]");
  m.def("fsla_carry_backward_write_arms() -> int[][]");
  m.def("fsla_carry_plan_arms() -> int[][]");
  m.def("fsla_readout_arms() -> int[][]");
  m.def("fsla_intra_backward_arms() -> int[][]");
  m.def("fsla_readout_backward_arms() -> int[][]");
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
      "fsla_step_bytes(int device, int[] widths, int[] masked, int read_terms, int writers, int channels, int hidden, int gains, int tokens) -> int[]");
}

STABLE_TORCH_LIBRARY_IMPL(fsla, CompositeExplicitAutograd, m) {
  m.impl("carry_backward_plan_bytes", TORCH_BOX(&fsla::carry_backward_plan::bytes));
  m.impl("carry_backward_plan", TORCH_BOX(&fsla::carry_backward_plan::run));
  m.impl("readout_backward_bytes", TORCH_BOX(&fsla::readout_backward::bytes));
  m.impl("readout_backward", TORCH_BOX(&fsla::readout_backward::run));
  m.impl("carry_backward_read_bytes", TORCH_BOX(&fsla::carry_backward_read::bytes));
  m.impl("carry_backward_read", TORCH_BOX(&fsla::carry_backward_read::run));
  m.impl("carry_backward_write_bytes", TORCH_BOX(&fsla::carry_backward_write::bytes));
  m.impl("carry_backward_write", TORCH_BOX(&fsla::carry_backward_write::run));
  m.impl("intra_backward_bytes", TORCH_BOX(&fsla::intra_backward::bytes));
  m.impl("intra_backward", TORCH_BOX(&fsla::intra_backward::run));
  m.impl("produce_prefill_backward_bytes", TORCH_BOX(&fsla::produce_prefill_backward::bytes));
  m.impl("produce_prefill_backward", TORCH_BOX(&fsla::produce_prefill_backward::run));
  m.impl("carry_plan", TORCH_BOX(&fsla::carry_plan::run));
  m.impl("carry", TORCH_BOX(&fsla::carry::run));
  m.impl("fsla_carry_arms", TORCH_BOX(&fsla::carry::arms));
  m.impl("produce_decode", TORCH_BOX(&fsla::produce_decode::run));
  m.impl("produce_prefill", TORCH_BOX(&fsla::produce_prefill::run));
  m.impl("fsla_produce_decode_arms", TORCH_BOX(&fsla::produce_decode::arms));
  m.impl("fsla_produce_prefill_backward_arms", TORCH_BOX(&fsla::produce_prefill_backward::arms));
  m.impl("fsla_produce_prefill_arms", TORCH_BOX(&fsla::produce_prefill::arms));
  m.impl("fsla_carry_backward_plan_arms", TORCH_BOX(&fsla::carry_backward_plan::arms));
  m.impl("fsla_carry_backward_read_arms", TORCH_BOX(&fsla::carry_backward_read::arms));
  m.impl("fsla_carry_backward_write_arms", TORCH_BOX(&fsla::carry_backward_write::arms));
  m.impl("fsla_carry_plan_arms", TORCH_BOX(&fsla::carry_plan::arms));
  m.impl("fsla_intra_arms", TORCH_BOX(&fsla::intra::arms));
  m.impl("intra", TORCH_BOX(&fsla::intra::run));
  m.impl("fsla_decode_arms", TORCH_BOX(&fsla::decode::arms));
  m.impl("decode", TORCH_BOX(&fsla::decode::run));
  m.impl("fsla_readout_arms", TORCH_BOX(&fsla::readout::arms));
  m.impl("fsla_intra_backward_arms", TORCH_BOX(&fsla::intra_backward::arms));
  m.impl("fsla_readout_backward_arms", TORCH_BOX(&fsla::readout_backward::arms));
  m.impl("readout", TORCH_BOX(&fsla::readout::run));
  m.impl("fsla_call_facts", TORCH_BOX(&fsla::plan::fsla_call_facts));
  m.impl("fsla_descriptor", TORCH_BOX(&fsla::plan::fsla_descriptor));
  m.impl("fsla_owed_kernels", TORCH_BOX(&fsla::plan::fsla_owed_kernels));
  m.impl("fsla_prefill_window", TORCH_BOX(&fsla::plan::fsla_prefill_window));
  m.impl("carry_plan_bytes", TORCH_BOX(&fsla::plan::carry_plan_bytes));
  m.impl("fsla_step_bytes", TORCH_BOX(&fsla::plan::fsla_step_bytes));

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
