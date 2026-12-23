// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The joint planes and their token-major output (docs/specs/kernels/intra.md#readout).
#include "readout/api.cuh"

#include <algorithm>
#include <limits>

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "plan/environment.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_arms.h"
#include "readout/blackwell/launch.cuh"
#include "readout_selection.inc"

namespace fsla::readout {

FSLA_DEFINE_ARM_SET(ReadoutArmSet, READOUT);

std::vector<std::vector<std::int64_t>> arms() { return ReadoutArmSet::rows(); }

namespace {

void operand(const Tensor& tensor, int device, Dtype dtype, Shape expected, const char* name) {
  check_operand(tensor, dtype, device, name);
  const auto dims = tensor.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected), ", got ", shape(dims));
  STD_TORCH_CHECK(reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr()) % alignof(uint4) == 0,
                  name, " requires a 16-byte aligned base");
}

}  // namespace

void run(Tensor num, Tensor den, Tensor y, double eps, std::vector<std::int64_t> descriptor) {
  check_arch_table();
  STD_TORCH_CHECK(num.is_cuda(), "readout num must be CUDA");
  const auto device = num.get_device_index();
  const DeviceGuard guard(device);
  const auto facts = plan::checked_descriptor<plan::prefill::Kernel>(descriptor, device, "readout");
  const auto [arm, tokens, channels, terms, sms] = plan::readout_call(facts);
  const auto dims = num.sizes();
  STD_TORCH_CHECK(dims.size() == 4 && dims[0] > 0 && dims[1] > 0,
                  "readout num needs [batch, write heads, tokens, d_v]");
  const auto batch = dims[0], heads = dims[1];
  STD_TORCH_CHECK(
      dims[3] > 0 && dims[3] <= blackwell::kMaxChannels && dims[3] % blackwell::kPiece == 0,
      "readout at ", dims[3], " value channels is not built: it takes a multiple of 8 up to 128");
  STD_TORCH_CHECK(tokens > 0 && tokens % plan::IntraLayout::kWriteTile == 0,
                  "readout takes whole 64-token row tiles");
  STD_TORCH_CHECK(terms % batch == 0 && terms / batch >= heads && (terms / batch) % heads == 0,
                  "readout needs a whole number of read terms per head");
  STD_TORCH_CHECK(batch * heads * tokens <= std::numeric_limits<int>::max(),
                  "readout token rows exceed the index range");
  operand(num, device, Dtype::Float, {batch, heads, tokens, channels}, "readout num");
  operand(den, device, Dtype::Float, {batch, heads, tokens}, "readout den");
  operand(y, device, Dtype::BFloat16, {batch, tokens, heads, channels}, "readout y");

  const auto out = reinterpret_cast<std::uintptr_t>(y.const_data_ptr());
  for (const auto* input : {&num, &den}) {
    const auto in = reinterpret_cast<std::uintptr_t>(input->const_data_ptr());
    STD_TORCH_CHECK(
        out + y.numel() * sizeof(__nv_bfloat16) <= in || in + input->numel() * sizeof(float) <= out,
        "readout output overlaps an input plane");
  }

  arm_switch<ReadoutArmSet>({arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    const auto status = blackwell::launch<Row::values[0]>(
        num.const_data_ptr<float>(), den.const_data_ptr<float>(),
        static_cast<__nv_bfloat16*>(y.mutable_data_ptr()), static_cast<float>(eps), batch, tokens,
        heads, channels, sms, current_stream(device));
    STD_TORCH_CHECK(status == cudaSuccess, "readout launch failed: ", cudaGetErrorString(status));
  });
}

}  // namespace fsla::readout
