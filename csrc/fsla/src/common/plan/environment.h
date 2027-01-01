// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE RUN-TIME ENVIRONMENT (docs/specs/interface/descriptors.md)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "plan/planner.h"

namespace fsla::plan {

struct DeviceFacts {
  Named read;
  std::string model;
  int cc;
  int sms;
};

const DeviceFacts& device_facts(int device);

//: a call's descriptor, held for the kernel `serving` (empty: the op's own call)
template <typename K>
typename K::Descriptor descriptor_of(int device, const Named& call, std::string_view serving = {});

template <typename K>
typename K::Descriptor checked_descriptor(const std::vector<std::int64_t>& words, int device,
                                          std::string_view serving = {});

//: the producer's call as its operands state it
struct ProduceCall {
  std::vector<std::int64_t> widths;
  std::int64_t read_terms, write_heads, hidden, d_v, batch_terms;
  bool solves[3];
  bool tied;
};

struct ProducePrefillSelection {
  int save_for_backward;
  std::int64_t l2_bytes, sm_count;
};

struct ProduceDecodeSelection {
  int stamp;
  std::int64_t sm_count;
};

ProducePrefillSelection select_produce_prefill(const std::vector<std::int64_t>& words, int device,
                                               const ProduceCall& call, std::int64_t tokens,
                                               bool save_for_backward);
ProduceDecodeSelection select_produce_decode(const std::vector<std::int64_t>& words, int device,
                                             const ProduceCall& call);

}  // namespace fsla::plan
