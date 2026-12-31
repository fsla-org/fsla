// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
#include "readout_backward/api.cuh"

#include <algorithm>
#include <limits>

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "plan/environment.h"
#include "plan/prefill_arms.h"
#include "plan/prefill_backward/contract.h"
#include "plan/prefill_backward_arms.h"
#include "readout_backward/blackwell/launch.cuh"
#include "readout_backward_selection.inc"

namespace fsla::readout_backward {

FSLA_DEFINE_ARM_SET(ReadoutBackwardArmSet, READOUT_BACKWARD);

std::vector<std::vector<std::int64_t>> arms() { return ReadoutBackwardArmSet::rows(); }

namespace {

using Index = std::int64_t;

struct Span {
  std::uintptr_t base, end;
  const char* name;

  void disjoint(Span other) const {
    STD_TORCH_CHECK(end <= other.base || other.end <= base, name, " overlaps ", other.name);
  }
};

Span plane(const Tensor& tensor, int device, Shape expected, const char* name,
           Dtype dtype = Dtype::Float) {
  check_operand(tensor, dtype, device, name);
  const auto dims = tensor.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected));
  const auto base = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
  const auto alignment = dims.size() == 4 ? alignof(float4) : alignof(float);
  STD_TORCH_CHECK(base % alignment == 0, name, " requires an aligned base");
  return {base,
          base + tensor.numel() * (dtype == Dtype::Float ? sizeof(float) : sizeof(std::uint16_t)),
          name};
}

plan::SeedCall select_call(Index device, const std::vector<Index>& descriptor) {
  STD_TORCH_CHECK(device >= 0 && device <= std::numeric_limits<int>::max(),
                  "invalid readout backward device");
  const auto facts = plan::checked_descriptor<plan::prefill_backward::Kernel>(
      descriptor, static_cast<int>(device), "readout_backward");
  const auto call = plan::seed_call(facts);
  const auto [arm, tokens, logical, heads, terms, count, channels] = call;
  constexpr auto tile = plan::IntraLayout::kWriteTile;
  STD_TORCH_CHECK(tokens % tile == 0 && logical <= tokens && logical > tokens - tile,
                  "readout backward needs the logical token count in the last physical tile");
  STD_TORCH_CHECK(
      channels % 8 == 0 && count % terms == 0 && (count / terms) % heads == 0
          && plan::token_rows_fit(count / terms, tokens),
      "readout backward needs complete writers, 8-channel pieces and valid row indices");

  return call;
}

}  // namespace

std::vector<Index> bytes(Index device, std::vector<Index> descriptor,
                         std::optional<Index> allowance) {
  STD_TORCH_CHECK(!allowance || *allowance >= 0, "negative workspace allowance");
  select_call(device, descriptor);
  return {0, 1};
}

void run(Tensor num, Tensor den, Tensor dy, Tensor dn, Tensor dd, std::optional<Tensor> r,
         double eps, Tensor scratch, std::vector<Index> descriptor) {
  const auto device = check_arch_table(num, "readout backward num");
  const DeviceGuard guard(device);
  const auto [arm, tokens, logical, heads, terms, count, channels] =
      select_call(device, descriptor);
  STD_TORCH_CHECK(
      eps >= std::numeric_limits<float>::min() && eps <= std::numeric_limits<float>::max(),
      "readout backward eps must be in the positive normal FP32 range");
  check_operand(scratch, Dtype::Byte, device, "readout backward scratch");
  STD_TORCH_CHECK(scratch.sizes().size() == 1 && scratch.numel() == 0,
                  "readout backward needs empty scratch");
  const auto batch = count / terms / heads;
  const auto n = plane(num, device, {batch, heads, tokens, channels}, "num");
  const auto m = plane(den, device, {batch, heads, tokens}, "den");
  const auto u = plane(dn, device, {batch, heads, tokens, channels}, "d_num");
  const auto v = plane(dd, device, {batch, heads, tokens}, "d_den");
  const auto g = plane(dy, device, {batch, tokens, heads, channels}, "dy", Dtype::BFloat16);
  auto check_output = [&](Span out) {
    out.disjoint(n);
    out.disjoint(m);
    out.disjoint(g);
  };
  check_output(u);
  check_output(v);
  u.disjoint(v);
  if (r) {
    const auto inverse = plane(*r, device, {batch, heads, tokens}, "r");
    check_output(inverse);
    inverse.disjoint(u);
    inverse.disjoint(v);
  }

  const blackwell::Arguments args{static_cast<const float4*>(num.const_data_ptr()),
                                  den.const_data_ptr<float>(),
                                  static_cast<const uint2*>(dy.const_data_ptr()),
                                  static_cast<float4*>(dn.mutable_data_ptr()),
                                  dd.mutable_data_ptr<float>(),
                                  r ? r->mutable_data_ptr<float>() : nullptr,
                                  RowDivisor::of(static_cast<unsigned>(heads)),
                                  static_cast<unsigned>(count / terms),
                                  static_cast<unsigned>(tokens),
                                  static_cast<unsigned>(logical),
                                  static_cast<unsigned>(channels / 4),
                                  static_cast<float>(eps)};
  arm_switch<ReadoutBackwardArmSet>({arm[0]}, [&](auto key) {
    using Row = decltype(key);
    FSLA_CUDA_CHECK(blackwell::launch<Row::values[0]>(args, current_stream(device)));
  });
}

}  // namespace fsla::readout_backward
