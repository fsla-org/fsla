// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// Both numerical launches bind their own planner before the dependent CTA grid.
#pragma once

#include <string_view>
#include "carry_backward_plan/api.cuh"
#include "carry_backward_plan/blackwell/launch.cuh"
#include "plan/prefill_arms.h"

namespace fsla::carry_backward_plan {

struct Binding {
  plan::CarryCall call;
  std::int64_t writers, heads;
  unsigned logical;
  bool reverse;

  std::int64_t size(const std::vector<std::int64_t>& masked) const;
};

Binding binding_of(int device, const std::vector<std::int64_t>& widths, const std::string& consumer,
                   const std::vector<std::int64_t>& descriptor,
                   std::string_view serving = "carry_backward_plan");

blackwell::Arguments prepare(const Binding& binding, int device, Tensor& workspace,
                             const Tensor& density, const std::vector<Tensor>& masks,
                             const std::vector<std::int64_t>& slots);
void dispatch(const plan::CarryCall& call, const blackwell::Arguments& args, int sms,
              cudaStream_t stream);

}  // namespace fsla::carry_backward_plan
