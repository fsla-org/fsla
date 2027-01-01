// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// THE PLANNER ON A SYNTHETIC ENVIRONMENT (docs/specs/interface/descriptors.md)
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "plan/decode/contract.h"
#include "plan/kernel_arms.h"
#include "plan/planner.h"
#include "plan/prefill/contract.h"
#include "plan/prefill_backward/contract.h"
#include "plan/produce_prefill_backward/contract.h"
#include "plan/step_memory.h"

namespace {

using fsla::plan::Named;
using Decode = fsla::plan::decode::Kernel;
using Prefill = fsla::plan::prefill::Kernel;
using ProduceDecode = fsla::plan::produce_decode::Kernel;
using ProducePrefill = fsla::plan::produce_prefill::Kernel;

[[noreturn]] void refuse(const std::string& why) {
  std::fprintf(stderr, "plan_tool: %s\n", why.c_str());
  std::exit(1);
}

Named parse(const std::string& text, std::vector<std::string>& keep) {
  Named out;
  std::size_t at = 0;
  while (at < text.size()) {
    std::size_t end = text.find(',', at);
    if (end == std::string::npos) end = text.size();
    std::string cell = text.substr(at, end - at);
    std::size_t eq = cell.find('=');
    if (eq == std::string::npos) refuse("'" + cell + "' is no name=value");
    keep.push_back(cell.substr(0, eq));
    out.emplace_back(std::string_view(keep.back()), std::stoll(cell.substr(eq + 1)));
    at = end + 1;
  }
  return out;
}

//: A KERNEL'S DESCRIPTOR OF A CALL ON A DEVICE (`K`: decode or prefill), for the kernel `serving` (empty: the op's own call)
template <typename K>
void print_descriptor(const Named& device_facts, const Named& call_facts, const std::string& model,
                      const std::string& serving) {
  const auto device = fsla::plan::device_descriptor<K>(device_facts, model);
  if (!device.ok()) refuse(device.refusal);
  const auto call = fsla::plan::describe<K>(device.descriptor, call_facts, model, serving);
  if (!call.ok()) refuse(call.refusal);
  std::printf("descriptor: %s\n", fsla::plan::spell<K>(call.descriptor).c_str());
  if constexpr (std::is_same_v<K, Prefill>) {
    if (serving == fsla::plan::family::Carry::name
        || serving == fsla::plan::family::CarryPlan::name) {
      const auto shape = fsla::plan::carry_call(call.descriptor);
      if (!shape.arm.levels) refuse("stored_level order must be a permutation");
      const auto arm = shape.arm;
      std::printf("box: volume=%d slices=%d blocks_per_writer=%lld inner=%d\n", shape.volume(),
                  shape.slices(), static_cast<long long>(shape.blocks_per_writer()),
                  shape.order[0]);
      std::printf("arm: levels=%d share=%d window=%d stamp=%d\n", arm.levels, arm.share, arm.window,
                  arm.stamp);
    }
  }
}

//: The producer descriptor and the arm selected for a concrete call.
void print_produce_decode(const Named& device_facts, const Named& call_facts,
                          const std::string& model) {
  const auto device = fsla::plan::device_descriptor<ProduceDecode>(device_facts, model);
  if (!device.ok()) refuse(device.refusal);
  const auto call = fsla::plan::describe<ProduceDecode>(device.descriptor, call_facts, model);
  if (!call.ok()) refuse(call.refusal);
  std::printf("descriptor: %s\n", fsla::plan::spell<ProduceDecode>(call.descriptor).c_str());
  const auto arm = fsla::plan::produce_decode_arm(call.descriptor);
  std::printf("arm: stamp=%d\n", arm.stamp);
}

//: The producer descriptor and the arm selected for a concrete call.
void print_produce_prefill(const Named& device_facts, const Named& call_facts,
                           const std::string& model) {
  const auto device = fsla::plan::device_descriptor<ProducePrefill>(device_facts, model);
  if (!device.ok()) refuse(device.refusal);
  const auto call = fsla::plan::describe<ProducePrefill>(device.descriptor, call_facts, model);
  if (!call.ok()) refuse(call.refusal);
  std::printf("descriptor: %s\n", fsla::plan::spell<ProducePrefill>(call.descriptor).c_str());
  const auto arm = fsla::plan::produce_prefill_arm(call.descriptor);
  std::printf("arm: save_for_backward=%d\n", arm.save_for_backward);
}

//: A COMMA LIST of numbers
std::vector<std::int64_t> parse_numbers(const std::string& text) {
  std::vector<std::int64_t> out;
  std::size_t at = 0;
  while (at < text.size()) {
    std::size_t end = text.find(',', at);
    if (end == std::string::npos) end = text.size();
    out.push_back(std::stoll(text.substr(at, end - at)));
    at = end + 1;
  }
  return out;
}

void print_step(const std::string& text) {
  const auto v = parse_numbers(text);
  if (v.size() < 10 || v[0] < 1 || v[0] > INT32_MAX || v[1] < 1 || v[4] < 1 || v[4] > 128
      || !fsla::plan::ProduceLayout::valid_hidden(v[5]) || v[4] % 8)
    refuse(
        "--step takes tokens,sms,batch_terms,writers,channels,hidden,gains,read_mask,write_mask,widths...");
  const std::vector<std::int64_t> widths(v.begin() + 9, v.end()),
      masks(v.begin() + 7, v.begin() + 9);
  const auto carry = fsla::plan::carry_shape(widths, masks, v[2], v[3]);
  if (!carry.levels) refuse("invalid carry shape");
  if (v[6] < 0 || v[6] > carry.read_terms + 1) refuse("invalid step gain count");
  const fsla::plan::StepShape step{carry, v[4], v[5], v[6]};
  const auto size = step.bytes(v[3], v[0], widths);
  const auto bits = fsla::plan::width_bits(widths);
  std::printf(
      "{\"workspace\":%lld,\"inputs\":%lld,\"fill\":%lld,\"ctas\":%lld,\"intra_tokens\":%d}\n",
      static_cast<long long>(size.workspace), static_cast<long long>(size.inputs),
      static_cast<long long>(step.fill_heads(bits, v[1])),
      static_cast<long long>(step.launch(bits).blocks_per_writer()), step.kIntraTokens);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--step") {
    print_step(argv[2]);
    return 0;
  }
  std::string kernel, device_text, call_text, model, serving;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string flag = argv[i];
    if (flag == "--kernel") {
      kernel = argv[i + 1];
    } else if (flag == "--device") {
      device_text = argv[i + 1];
    } else if (flag == "--call") {
      call_text = argv[i + 1];
    } else if (flag == "--model") {
      model = argv[i + 1];
    } else if (flag == "--serving") {
      serving = argv[i + 1];
    } else {
      refuse("unknown argument " + flag);
    }
  }
  if (argc % 2 == 0 || kernel.empty() || device_text.empty() || call_text.empty()) {
    refuse(
        "usage: plan_tool --kernel FAMILY --device name=v,... --call name=v,... "
        "[--model text] [--serving kernel] (the kernel's descriptor of the call, and the producer's arm) | "
        "plan_tool --step tokens,sms,batch_terms,writers,channels,hidden,gains,read_mask,write_mask,widths...");
  }

  std::vector<std::string> keep;
  keep.reserve(64);
  const Named device_facts = parse(device_text, keep);
  const Named call_facts = parse(call_text, keep);
  if (kernel == "decode") {
    print_descriptor<Decode>(device_facts, call_facts, model, serving);
  } else if (kernel == "prefill") {
    print_descriptor<Prefill>(device_facts, call_facts, model, serving);
  } else if (kernel == "prefill_backward") {
    print_descriptor<fsla::plan::prefill_backward::Kernel>(device_facts, call_facts, model,
                                                           serving);
  } else if (kernel == "produce_prefill_backward") {
    print_descriptor<fsla::plan::produce_prefill_backward::Kernel>(device_facts, call_facts, model,
                                                                   serving);
  } else if (kernel == "produce_decode") {
    print_produce_decode(device_facts, call_facts, model);
  } else if (kernel == "produce_prefill") {
    print_produce_prefill(device_facts, call_facts, model);
  } else {
    refuse(
        "no kernel '" + kernel
        + "': the kernels are decode, prefill, produce_decode, produce_prefill, prefill_backward and produce_prefill_backward");
  }
  return 0;
}
