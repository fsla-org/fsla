// THE STAMPED ARMS' OPERATORS -- the tree's own library's alone (docs/specs/measurement/stamps.md, docs/guides/build-graph.md#two-libraries):
// a stamped arm's rows bound, its launches listed, a held call's passes, a launch's record written into the run. A kernel
// stamps at a stamp level above none, which only an internal descriptor states, so the distributed library links no stamped
// arm and not this unit: `torch.ops.fsla.fsla_trace_*` exists where a stamped arm does. Registered through torch's stable ABI
// as the registration unit's operators are (fsla_api.cpp), a fragment of the same namespace.

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <torch/csrc/stable/library.h>

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>

#include "carry_plan/blackwell/plan_stamps.h"
#include "common/stamp_rows.cuh"
#include "produce_decode/blackwell/decode_stamps.h"
#include "common/torch_seam.cuh"
#include "decode/stamps.h"

using fsla::Tensor;

namespace {

//: FIXED by the name the producer's stamped arm binds its rows under (produce_decode/blackwell/produce_decode_arm.cuh).
constexpr const char* kProducer = "produce_decode_kernel";

//: A unit's constant is shared by all streams. Only one recording may own it, through
//: completion of the last queued use. Plain launches never acquire this lock.
std::mutex recording_mutex;

struct Recording {
  std::unique_lock<std::mutex> lock{recording_mutex, std::try_to_lock};
  Tensor rows;

  explicit Recording(const Tensor& buffer) : rows(buffer) {
    STD_TORCH_CHECK(lock.owns_lock(), "another thread has stamp rows bound");
  }

  bool drained = false;

  cudaError_t drain() {
    const auto& b = fsla::stamp_rows::bound();
    const fsla::DeviceGuard guard(b.device);
    const cudaError_t status = cudaStreamSynchronize(b.stream);
    drained = true;
    return status;
  }

  ~Recording() {
    if (!drained) drain();
  }
};

//: Construct after the thread's launch list so the stream drains before that list is destroyed.
std::optional<Recording>& recording() {
  fsla::stamp_rows::bound();
  static thread_local std::optional<Recording> active;
  return active;
}

void trace_reset_op() {
  auto& active = recording();
  const cudaError_t status = active ? active->drain() : cudaSuccess;
  active.reset();
  fsla::stamp_rows::reset();
  FSLA_CUDA_CHECK(status);
}

//: THE ENTRIES BOUND, the launches listed, a launch's record written into the run (`common/stamp_rows.cuh`)
void trace_bind_op(Tensor& rows) {
  STD_TORCH_CHECK(rows.is_cuda() && rows.scalar_type() == fsla::Dtype::Int && rows.is_contiguous()
                      && rows.dim() == 2 && rows.size(1) == 2,
                  "the stamp entries are a contiguous CUDA int32 [entries, 2] tensor, got ",
                  fsla::shape(rows.sizes()));
  STD_TORCH_CHECK(fsla::stamp_rows::bound().pass == fsla::stamp_rows::Pass::kLive,
                  "cannot replace stamp rows during a held call");
  //: Warpline writes both words of each entry in one st.v2.u32, even for a sliced tensor.
  auto* data = rows.mutable_data_ptr();
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(data) % sizeof(warpline::Entry) == 0,
                  "stamp entries require an 8-byte aligned base");
  const auto device = rows.get_device_index();
  const auto stream = fsla::current_stream(device);
  auto* entries = static_cast<warpline::Entry*>(data);
  const auto capacity = rows.size(0);
  trace_reset_op();
  recording().emplace(rows);
  fsla::stamp_rows::bind_rows(entries, capacity, stream, device);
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
      [](warpline::host::Record& rec, const std::string& kernel, int64_t warps) {
        if (kernel == "carry_plan_kernel") fsla::carry_plan::blackwell::PlanStamps::declare(rec);
        if (kernel == kProducer) fsla::produce_decode::blackwell::DecodeStamps::declare(rec);
        fsla::decode::stamps::declare(rec, kernel, warps);
      },
      [](const std::string& kernel, int64_t, int64_t warp) {
        return kernel == kProducer ? fsla::produce_decode::blackwell::DecodeStamps::role(warp)
                                   : std::string("warp");
      });
}

}  // namespace

STABLE_TORCH_LIBRARY_FRAGMENT(fsla, m) {
  m.def("fsla_trace_bind(Tensor(a!) rows) -> ()");
  m.def("fsla_trace_launches() -> str");
  m.def("fsla_trace_hold() -> bool");
  m.def("fsla_trace_play() -> ()");
  m.def("fsla_trace_reset() -> ()");
  m.def("fsla_trace_done() -> ()");
  m.def("fsla_trace_write(Tensor rows, int launch, str name, float plain, float recorded) -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(fsla, CompositeExplicitAutograd, m) {
  m.impl("fsla_trace_bind", TORCH_BOX(&trace_bind_op));
  m.impl("fsla_trace_launches", TORCH_BOX(&trace_launches_op));
  m.impl("fsla_trace_hold", TORCH_BOX(&trace_hold_op));
  m.impl("fsla_trace_play", TORCH_BOX(&trace_play_op));
  m.impl("fsla_trace_reset", TORCH_BOX(&trace_reset_op));
  m.impl("fsla_trace_done", TORCH_BOX(&trace_done_op));
  m.impl("fsla_trace_write", TORCH_BOX(&trace_write_op));
}
