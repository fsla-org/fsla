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
#include "plan/segments.h"

namespace {

using fsla::plan::Named;
using Decode = fsla::plan::decode::Kernel;
using Prefill = fsla::plan::prefill::Kernel;
using Produce = fsla::plan::produce::Kernel;
using ProduceBackward = fsla::plan::produce_backward::Kernel;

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

//: THE PRODUCER'S PROFILE ON A DEVICE AND A CALL (`K`: the forward's `produce` or the backward profile's `produce_backward`): the
//: descriptor and its matcher's arm
template <typename K>
void print_produce(const Named& device_facts, const Named& call_facts, const std::string& model) {
  const auto device = fsla::plan::device_descriptor<K>(device_facts, model);
  if (!device.ok()) refuse(device.refusal);
  const auto call = fsla::plan::describe<K>(device.descriptor, call_facts, model);
  if (!call.ok()) refuse(call.refusal);
  std::printf("descriptor: %s\n", fsla::plan::spell<K>(call.descriptor).c_str());
  const auto arm = fsla::plan::produce_arm(call.descriptor);
  std::printf("arm: residues=%d decode=%d stamp=%d\n", arm.residues, arm.decode, arm.stamp);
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

//: THE SEGMENT PLANS of calls (`length,max_tokens,max_heads,batch,heads,window`, `;` between them; a maximum 0 is no limit): a line of JSON each, `steps` 0 where the call has no plan
void print_segments(const std::string& text) {
  std::size_t at = 0;
  while (at <= text.size()) {
    std::size_t end = text.find(';', at);
    if (end == std::string::npos) end = text.size();
    const std::vector<std::int64_t> v = parse_numbers(text.substr(at, end - at));
    if (v.size() != 6 || v[0] < 1 || v[1] < fsla::plan::kNoMaximum || v[2] < fsla::plan::kNoMaximum
        || v[3] < 1 || v[4] < 1 || v[5] < 1) {
      refuse(
          "--segments takes length,max_tokens,max_heads,batch,heads,window (a maximum 0: no limit)");
    }
    const auto plan =
        fsla::plan::segment_plan(v[0], v[1], v[2], v[3], v[4], static_cast<int>(v[5]));
    std::printf("{\"steps\":%lld,\"tokens\":%lld,\"sequences\":%lld,\"heads\":%lld}\n",
                static_cast<long long>(plan.steps), static_cast<long long>(plan.tokens),
                static_cast<long long>(plan.sequences), static_cast<long long>(plan.heads));
    at = end + 1;
  }
}

//: THE SHAPE of `--step` and `--cut`: the carry shape and its value width, the same arguments each
fsla::plan::StepShape step_shape(const std::vector<std::int64_t>& v, std::size_t widths_at) {
  const std::vector<std::int64_t> widths(v.begin() + widths_at, v.end()),
      masks(v.begin() + 6, v.begin() + 8);
  const auto carry = fsla::plan::carry_shape(widths, masks, v[3], v[4]);
  if (!carry.levels) refuse("invalid carry shape");
  return {carry, v[4], v[5]};
}

void print_step(const std::string& text) {
  const auto v = parse_numbers(text);
  if (v.size() < 9 || v[0] < 1 || v[0] > INT32_MAX || v[1] < 1 || v[1] > INT32_MAX || v[2] < 1
      || v[5] < 1 || v[5] > 128 || v[5] % 8)
    refuse(
        "--step takes tokens,window,limit,batch_terms,writers,channels,read_mask,write_mask,widths...");
  const auto step = step_shape(v, 8);
  const auto size = step.bytes(v[4], v[0]);
  if (!size.workspace) refuse("step exceeds int64 bytes");
  std::printf("{\"workspace\":%lld,\"inputs\":%lld}\n", static_cast<long long>(size.workspace),
              static_cast<long long>(size.inputs));
}

//: THE HEADS-FIRST POLICY under a byte limit: the cut, its fill bound and the carry's CTAs a write head
void print_cut(const std::string& text) {
  const auto v = parse_numbers(text);
  if (v.size() < 11 || v[0] < 1 || v[0] > INT32_MAX || v[1] < 1 || v[1] > INT32_MAX || v[2] < 1
      || v[5] < 1 || v[5] > 128 || v[5] % 8 || v[8] < 1 || v[4] % v[8] || v[9] < 1)
    refuse(
        "--cut takes length,window,limit,batch_terms,writers,channels,read_mask,write_mask,batch,sms,"
        "widths...");
  const auto step = step_shape(v, 10);
  const std::vector<std::int64_t> widths(v.begin() + 10, v.end());
  const fsla::plan::HeadCut cut{v[8], fsla::plan::width_bits(widths), v[9]};
  const auto policy = step.policy(v[2], static_cast<int>(v[1]), v[0], cut);
  std::printf("{\"served\":%d,\"tokens\":%lld,\"heads\":%lld,\"fill\":%lld,\"ctas\":%lld}\n",
              policy.served ? 1 : 0, static_cast<long long>(policy.tokens),
              static_cast<long long>(policy.heads), static_cast<long long>(step.fill_heads(cut)),
              static_cast<long long>(step.ctas_per_head(cut.total_bits)));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--step") {
    print_step(argv[2]);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--cut") {
    print_cut(argv[2]);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--segments") {
    print_segments(argv[2]);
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
        "usage: plan_tool --kernel decode|prefill|produce|produce_backward --device name=v,... --call name=v,... "
        "[--model text] [--serving kernel] (the kernel's descriptor of the call, and the producer's arm) | "
        "plan_tool --segments length,max_tokens,max_heads,batch,heads,window;... (the segment plan of a call, no device)");
  }

  std::vector<std::string> keep;
  keep.reserve(64);
  const Named device_facts = parse(device_text, keep);
  const Named call_facts = parse(call_text, keep);
  if (kernel == "decode") {
    print_descriptor<Decode>(device_facts, call_facts, model, serving);
  } else if (kernel == "prefill") {
    print_descriptor<Prefill>(device_facts, call_facts, model, serving);
  } else if (kernel == "produce") {
    print_produce<Produce>(device_facts, call_facts, model);
  } else if (kernel == "produce_backward") {
    print_produce<ProduceBackward>(device_facts, call_facts, model);
  } else {
    refuse("no kernel '" + kernel
           + "': the kernels are decode, prefill, produce and produce_backward");
  }
  return 0;
}
