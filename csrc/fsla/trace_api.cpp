// THE STAMPED ARMS' OPERATORS -- the tree's own library's alone (docs/specs/measurement/stamps.md, docs/guides/build-graph.md#two-libraries):
// a stamped arm's rows bound, its launches listed, a held call's passes, a launch's record written into the run. A kernel
// stamps at a stamp level above none, which only an internal descriptor states, so the distributed library links no stamped
// arm and not this unit: `torch.ops.fsla.fsla_trace_*` exists where a stamped arm does. Registered through torch's stable ABI
// as the registration unit's operators are (fsla_api.cpp), a fragment of the same namespace.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <torch/csrc/stable/library.h>

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"
#include "common/torch_seam.cuh"
#include "src/carry/carry_stamps.cuh"
#include "src/carry_plan/carry_plan_stamps.cuh"

using fsla::Tensor;

namespace {

//: THE ENTRIES BOUND, the launches listed, a launch's record written into the run (`common/stamp_rows.cuh`)
void trace_bind_op(Tensor& rows) {
  STD_TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == fsla::Dtype::Int && rows.is_contiguous()
                      && rows.dim() == 2 && rows.size(1) == 2,
                  "the stamp entries are a contiguous CUDA int32 [entries, 2] tensor, got ",
                  fsla::shape(rows.sizes()));
  fsla::stamp_rows::bind_rows(reinterpret_cast<warpline::Entry*>(rows.mutable_data_ptr()),
                              rows.size(0));
}

std::string trace_launches_op() { return fsla::stamp_rows::launches(); }

//: A CALL OF SEVERAL LAUNCHES HELD (docs/specs/measurement/stamps.md#bound-before-the-first-launch): its first pass binds every
//: launch's rows and launches none, its second launches each on them, so no copy sits between two of its launches
bool trace_hold_op() { return fsla::stamp_rows::hold(); }

void trace_play_op() { fsla::stamp_rows::play(); }

void trace_done_op() { fsla::stamp_rows::done(); }

bool trace_write_op(const Tensor& rows, int64_t launch, std::string name, double plain,
                    double recorded) {
  STD_TORCH_CHECK(!rows.is_cuda() && rows.scalar_type() == fsla::Dtype::Int && rows.is_contiguous()
                      && rows.dim() == 2 && rows.size(0) == fsla::stamp_rows::bound().capacity
                      && rows.size(1) == 2,
                  "the entries are the bound buffer's host copy, int32 [",
                  fsla::stamp_rows::bound().capacity, ", 2]");
  return fsla::stamp_rows::write_record(
      reinterpret_cast<const warpline::Entry*>(rows.const_data_ptr()), launch, name, plain,
      recorded,
      //: each built kernel's sites and its warps' roles (the planning launch's by its CTA, the carry's by its warp); any other record names its
      //: warps by their kind
      [](warpline::host::Record& rec, const std::string& kernel, int64_t) {
        if (kernel == "carry_plan_kernel") fsla::carry_plan::sites::declare(rec);
        if (kernel == "carry_cta_kernel") fsla::carry::sites::declare(rec);
      },
      [](const std::string& kernel, int64_t cta, int64_t warp) {
        if (kernel == "carry_plan_kernel") return fsla::carry_plan::sites::role_of(cta);
        if (kernel == "carry_cta_kernel") return fsla::carry::sites::role_of(warp);
        return std::string("warp");
      });
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(fsla, m) {
  m.def("fsla_trace_bind(Tensor(a!) rows) -> ()");
  m.def("fsla_trace_launches() -> str");
  m.def("fsla_trace_hold() -> bool");
  m.def("fsla_trace_play() -> ()");
  m.def("fsla_trace_done() -> ()");
  m.def("fsla_trace_write(Tensor rows, int launch, str name, float plain, float recorded) -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(fsla, CompositeExplicitAutograd, m) {
  m.impl("fsla_trace_bind", TORCH_BOX(&trace_bind_op));
  m.impl("fsla_trace_launches", TORCH_BOX(&trace_launches_op));
  m.impl("fsla_trace_hold", TORCH_BOX(&trace_hold_op));
  m.impl("fsla_trace_play", TORCH_BOX(&trace_play_op));
  m.impl("fsla_trace_done", TORCH_BOX(&trace_done_op));
  m.impl("fsla_trace_write", TORCH_BOX(&trace_write_op));
}
