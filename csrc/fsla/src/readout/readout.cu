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

//: The layer slices a packed [batch, token, head, channel] parent. The view pointer
//: already includes every slice origin. Include pitch gaps when checking for aliasing.
blackwell::Destination destination(const Tensor& y, int device, std::int64_t batch,
                                   std::int64_t tokens, std::int64_t heads, std::int64_t channels,
                                   const Tensor& num, const Tensor& den) {
  STD_TORCH_CHECK(
      y.is_cuda() && y.get_device_index() == device && y.scalar_type() == Dtype::BFloat16,
      "readout y needs BF16 on the call's CUDA device");
  const auto dims = y.sizes();
  STD_TORCH_CHECK(
      dims.size() == 4 && dims[0] == batch && dims[2] == heads && dims[3] == channels
          && dims[1] <= tokens && dims[1] > tokens - plan::IntraLayout::kWriteTile,
      "readout y needs [batch, logical tokens, write heads, d_v] within the final tile");
  const auto strides = y.strides();
  //: Singleton axes contribute no offset. Their strides need not describe the packed parent.
  const auto width = heads * channels;
  const auto length = dims[1];
  const auto row_pitch = length == 1 ? width : strides[1];
  const auto batch_unit = length == 1 ? channels : row_pitch;
  STD_TORCH_CHECK(
      strides[3] == 1 && (heads == 1 || strides[2] == channels) && row_pitch >= width
          && row_pitch % channels == 0
          && (batch == 1 || (strides[0] / row_pitch >= length && strides[0] % batch_unit == 0)),
      "readout y needs contiguous heads and nonoverlapping token and batch pitches");
  const auto out = reinterpret_cast<std::uintptr_t>(y.const_data_ptr());
  STD_TORCH_CHECK(out % alignof(uint4) == 0, "readout y requires a 16-byte aligned base");
  const auto sb = batch == 1 ? 0 : static_cast<std::uint64_t>(strides[0]);
  const auto st = static_cast<std::uint64_t>(row_pitch);
  const auto room = (std::numeric_limits<std::uintptr_t>::max() - out) / sizeof(__nv_bfloat16);
  const auto payload = static_cast<std::uint64_t>(width);
  STD_TORCH_CHECK(
      payload <= room && static_cast<std::uint64_t>(length - 1) <= (room - payload) / st,
      "readout y address span overflows");
  const auto tail = (length - 1) * st + payload;
  STD_TORCH_CHECK(batch == 1 || static_cast<std::uint64_t>(batch - 1) <= (room - tail) / sb,
                  "readout y address span overflows");
  const auto end = out + ((batch - 1) * sb + tail) * sizeof(__nv_bfloat16);
  for (const auto* input : {&num, &den}) {
    const auto in = reinterpret_cast<std::uintptr_t>(input->const_data_ptr());
    STD_TORCH_CHECK(end <= in || (in <= out && input->numel() * sizeof(float) <= out - in),
                    "readout output overlaps an input plane");
  }
  return {sb / blackwell::kPiece, st / blackwell::kPiece, static_cast<unsigned>(dims[1])};
}

}  // namespace

void run(Tensor num, Tensor den, Tensor y, double eps, std::vector<std::int64_t> descriptor) {
  const auto device = check_arch_table(num, "readout num");
  const DeviceGuard guard(device);
  STD_TORCH_CHECK(
      eps >= std::numeric_limits<float>::min() && eps <= std::numeric_limits<float>::max(),
      "readout eps must be in the positive normal FP32 range");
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
  STD_TORCH_CHECK(plan::token_rows_fit(batch * heads, tokens),
                  "readout token rows exceed the index range");
  operand(num, device, Dtype::Float, {batch, heads, tokens, channels}, "readout num");
  operand(den, device, Dtype::Float, {batch, heads, tokens}, "readout den");
  const auto output = destination(y, device, batch, tokens, heads, channels, num, den);

  arm_switch<ReadoutArmSet>({arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    const auto status = blackwell::launch<Row::values[0]>(
        num.const_data_ptr<float>(), den.const_data_ptr<float>(),
        static_cast<__nv_bfloat16*>(y.mutable_data_ptr()), static_cast<float>(eps), batch, tokens,
        heads, channels, sms, output, current_stream(device));
    STD_TORCH_CHECK(status == cudaSuccess, "readout launch failed: ", cudaGetErrorString(status));
  });
}

}  // namespace fsla::readout
