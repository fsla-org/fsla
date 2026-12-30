// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>
#include "carry_backward_plan/api.cuh"
#include "carry_backward_read/api.cuh"
#include "carry_backward_write/api.cuh"
#include "intra_backward/api.cuh"
#include "produce_prefill_backward/api.cuh"
#include "readout_backward/api.cuh"
#include "plan/kernel_arms.h"
#include "plan/planner.h"

namespace fsla::plan {

//: Raw calls use the same family and serving name as the host binder. No device value is read.
template <class Family>
[[noreturn]] inline void match_owed(const std::vector<std::int64_t>& descriptor) {
  using K = std::tuple_element_t<0, typename Family::Kernels>;
  static_assert(std::is_base_of_v<OwedMatcher<K>, ArmFamily<Family>>);
  const auto call = from_words<K>(descriptor, Family::name);
  if (!call.ok()) throw std::runtime_error(call.refusal);
  throw std::logic_error("descriptor coverage and generated backward arms disagree");
}

}  // namespace fsla::plan

namespace fsla::carry_backward_plan {

std::int64_t bytes(std::int64_t, std::vector<std::int64_t>, std::vector<std::int64_t>, std::string,
                   std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::family::CarryBackwardPlan>(descriptor);
}

void run(Tensor, Tensor, std::vector<Tensor>, std::vector<std::int64_t>, std::vector<std::int64_t>,
         std::string, std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::family::CarryBackwardPlan>(descriptor);
}

}  // namespace fsla::carry_backward_plan

namespace fsla::carry_backward_read {

void run(std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>,
         std::vector<Tensor>, std::vector<std::int64_t>, std::vector<std::int64_t>, Tensor, Tensor,
         Tensor, Tensor, std::vector<Tensor>, std::optional<Tensor>, Tensor,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::family::CarryBackwardRead>(descriptor);
}

}  // namespace fsla::carry_backward_read

namespace fsla::carry_backward_write {

void run(std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>,
         std::vector<Tensor>, std::vector<std::int64_t>, std::vector<std::int64_t>, Tensor, Tensor,
         Tensor, Tensor, std::vector<Tensor>, Tensor, std::optional<Tensor>, Tensor,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::family::CarryBackwardWrite>(descriptor);
}

}  // namespace fsla::carry_backward_write

namespace fsla::intra_backward {

void run(std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>,
         std::vector<Tensor>, std::vector<std::int64_t>, std::vector<std::int64_t>, Tensor, Tensor,
         Tensor, Tensor, std::vector<Tensor>, std::vector<Tensor>, Tensor,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::family::IntraBackward>(descriptor);
}

}  // namespace fsla::intra_backward

namespace fsla::produce_prefill_backward {

void run(Tensor, Tensor, std::optional<Tensor>, Tensor, Tensor, std::vector<Tensor>,
         std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>,
         std::vector<std::int64_t>, std::vector<Tensor>, std::vector<Tensor>, Tensor, Tensor,
         std::vector<Tensor>, std::vector<Tensor>, Tensor, std::optional<Tensor>,
         std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
         std::vector<std::int64_t>, std::vector<std::int64_t>, std::vector<std::int64_t>,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::family::ProducePrefillBackward>(descriptor);
}

}  // namespace fsla::produce_prefill_backward

namespace fsla::readout_backward {

void run(Tensor, Tensor, Tensor, Tensor, Tensor, double eps, std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::family::ReadoutBackward>(descriptor);
}

}  // namespace fsla::readout_backward
