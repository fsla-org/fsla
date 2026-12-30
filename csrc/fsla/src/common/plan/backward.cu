// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>
#include "carry_backward_plan/api.cuh"
#include "carry_backward_read/api.cuh"
#include "carry_backward_write/api.cuh"
#include "intra_backward/api.cuh"
#include "produce_prefill_backward/api.cuh"
#include "readout_backward/api.cuh"
#include "plan/prefill_backward/contract.h"
#include "plan/produce_prefill_backward/contract.h"
#include "plan/planner.h"

namespace fsla::plan {

//: Raw calls use the same family and serving name as the host binder. No device value is read.
template <class K>
[[noreturn]] void match_owed(const std::vector<std::int64_t>& descriptor,
                             std::string_view serving) {
  const auto call = from_words<K>(descriptor, serving);
  if (!call.ok()) throw std::runtime_error(call.refusal);
  throw std::logic_error("descriptor coverage and generated backward arms disagree");
}

}  // namespace fsla::plan

namespace fsla::carry_backward_plan {

std::vector<std::int64_t> bytes(std::int64_t, std::vector<std::int64_t>, std::vector<std::int64_t>,
                                std::string, std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "carry_backward_plan");
}

void run(Tensor, Tensor, std::vector<Tensor>, std::vector<std::int64_t>, std::vector<std::int64_t>,
         std::string, std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "carry_backward_plan");
}

}  // namespace fsla::carry_backward_plan

namespace fsla::carry_backward_read {

std::vector<std::int64_t> bytes(std::int64_t, std::vector<std::int64_t>, std::vector<std::int64_t>,
                                std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "carry_backward_read");
}

void run(std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>,
         std::vector<Tensor>, std::vector<std::int64_t>, std::vector<std::int64_t>, Tensor, Tensor,
         Tensor, Tensor, std::vector<Tensor>, std::optional<Tensor>, Tensor, Tensor,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "carry_backward_read");
}

}  // namespace fsla::carry_backward_read

namespace fsla::carry_backward_write {

std::vector<std::int64_t> bytes(std::int64_t, std::vector<std::int64_t>, std::vector<std::int64_t>,
                                std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "carry_backward_write");
}

void run(std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>,
         std::vector<Tensor>, std::vector<std::int64_t>, std::vector<std::int64_t>, Tensor, Tensor,
         Tensor, Tensor, std::vector<Tensor>, Tensor, std::optional<Tensor>, Tensor, Tensor,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "carry_backward_write");
}

}  // namespace fsla::carry_backward_write

namespace fsla::intra_backward {

std::vector<std::int64_t> bytes(std::int64_t, std::vector<std::int64_t>, std::vector<std::int64_t>,
                                std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "intra_backward");
}

void run(std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>,
         std::vector<Tensor>, std::vector<std::int64_t>, std::vector<std::int64_t>, Tensor, Tensor,
         Tensor, Tensor, Tensor, std::vector<Tensor>, std::vector<Tensor>, Tensor, Tensor,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "intra_backward");
}

}  // namespace fsla::intra_backward

namespace fsla::produce_prefill_backward {

std::vector<std::int64_t> bytes(std::int64_t, std::vector<std::int64_t>, std::vector<std::int64_t>,
                                std::vector<std::int64_t>, std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::produce_prefill_backward::Kernel>(descriptor, "produce_prefill_backward");
}

void run(Tensor, Tensor, std::optional<Tensor>, Tensor, Tensor, std::vector<Tensor>,
         std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>, std::vector<Tensor>,
         std::vector<std::int64_t>, std::vector<Tensor>, std::vector<Tensor>, Tensor, Tensor,
         std::vector<Tensor>, std::vector<Tensor>, Tensor, std::optional<Tensor>,
         std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>, std::optional<Tensor>,
         std::vector<std::int64_t>, std::vector<std::int64_t>, std::vector<std::int64_t>, Tensor,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::produce_prefill_backward::Kernel>(descriptor, "produce_prefill_backward");
}

}  // namespace fsla::produce_prefill_backward

namespace fsla::readout_backward {

std::vector<std::int64_t> bytes(std::int64_t, std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "readout_backward");
}

void run(Tensor, Tensor, Tensor, Tensor, Tensor, std::optional<Tensor>, double, Tensor,
         std::vector<std::int64_t> descriptor) {
  plan::match_owed<plan::prefill_backward::Kernel>(descriptor, "readout_backward");
}

}  // namespace fsla::readout_backward
