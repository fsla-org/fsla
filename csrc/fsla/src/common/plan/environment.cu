// csrc/fsla/src/common/plan/environment.cu -- a device's facts read once, and the descriptors made
// from them, a kernel's contract at a time. see docs/specs/interface/descriptors.md

#include "common/torch_seam.cuh"
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <string>

#include "plan/decode/contract.h"
#include "plan/environment.h"
#include "plan/plan_api.cuh"
#include "plan/prefill/contract.h"
#include "plan/prefill_backward/contract.h"
#include "plan/produce_prefill_backward/contract.h"
#include "plan/prefill_arms.h"
#include "plan/produce_decode_arms.h"
#include "plan/produce_decode/contract.h"
#include "plan/produce_prefill_arms.h"
#include "plan/produce_prefill/contract.h"
#include "plan/step_memory.h"

namespace fsla::plan {

namespace {

template <typename K>
typename K::Descriptor settle_device(const DeviceFacts& facts);

//: THE ONE READ of a device: the properties and attributes the schema's DEVICE facts name, checked against every declared device contract
DeviceFacts read_device(int device) {
  cudaDeviceProp prop{};
  FSLA_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  int smem_per_sm = 0, smem_per_cta_optin = 0, l2_bytes = 0;
  FSLA_CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
  FSLA_CUDA_CHECK(
      cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
  FSLA_CUDA_CHECK(
      cudaDeviceGetAttribute(&smem_per_cta_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  const int cc = prop.major * 100 + prop.minor * 10;
  char pci[16];
  std::snprintf(pci, sizeof pci, "0x%x", prop.pciDeviceID);
  const std::string model = "cc=" + std::to_string(cc) + " pci=" + pci + " name=" + prop.name;
  Named read = {{"cc", cc},
                {"regs_per_sm", prop.regsPerMultiprocessor},
                {"smem_per_sm", smem_per_sm},
                {"smem_per_cta_optin", smem_per_cta_optin},
                {"max_threads_per_sm", prop.maxThreadsPerMultiProcessor},
                {"sm_count", prop.multiProcessorCount},
                {"l2_bytes", l2_bytes}};
  DeviceFacts facts{std::move(read), model, cc, prop.multiProcessorCount};
  if (!decode::Kernel::contract().empty() || !decode::Kernel::owed().empty()) {
    settle_device<decode::Kernel>(facts);
  }
  if (!prefill::Kernel::contract().empty() || !prefill::Kernel::owed().empty()) {
    settle_device<prefill::Kernel>(facts);
  }
  if (!produce_decode::Kernel::contract().empty() || !produce_decode::Kernel::owed().empty()) {
    settle_device<produce_decode::Kernel>(facts);
  }
  if (!produce_prefill::Kernel::contract().empty() || !produce_prefill::Kernel::owed().empty()) {
    settle_device<produce_prefill::Kernel>(facts);
  }
  return facts;
}

//: THE DEVICE'S DESCRIPTOR for kernel `K`: the read settled against `K`'s contract, refused when no context holds it
template <typename K>
typename K::Descriptor settle_device(const DeviceFacts& facts) {
  const Planned<K> planned = device_descriptor<K>(facts.read, facts.model);
  STD_TORCH_CHECK(planned.ok(), planned.refusal,
                  ". This binary is closed-world: it runs the devices the contract holds and "
                  "refuses the rest.");
  return planned.descriptor;
}

//: the device's descriptor for kernel `K`, settled once a device
template <typename K>
const typename K::Descriptor& kernel_device(int device) {
  static std::mutex mu;
  static std::map<int, typename K::Descriptor> settled;
  const std::lock_guard<std::mutex> hold(mu);
  const auto at = settled.find(device);
  if (at != settled.end()) return at->second;
  return settled.emplace(device, settle_device<K>(device_facts(device))).first->second;
}

//: THE KERNELS the planner serves: `run` is called with the definition of the one named `kernel`
template <typename Run>
auto with_kernel(const std::string& kernel, Run run) {
  if (kernel == prefill_backward::Kernel::name) return run(prefill_backward::Kernel{});
  if (kernel == produce_prefill_backward::Kernel::name)
    return run(produce_prefill_backward::Kernel{});
  if (kernel == decode::Kernel::name) return run(decode::Kernel{});
  if (kernel == produce_decode::Kernel::name) return run(produce_decode::Kernel{});
  if (kernel == produce_prefill::Kernel::name) return run(produce_prefill::Kernel{});
  STD_TORCH_CHECK(kernel == prefill::Kernel::name, "no kernel '", kernel,
                  "' is planned: the kernels are ", decode::Kernel::name, ", ",
                  prefill::Kernel::name, ", ", produce_decode::Kernel::name, ", ",
                  produce_prefill::Kernel::name, ", ", prefill_backward::Kernel::name, ", ",
                  produce_prefill_backward::Kernel::name);
  return run(prefill::Kernel{});
}

Named named_call(const std::string& kernel, const std::vector<int64_t>& call,
                 const std::string_view* names, std::size_t count) {
  STD_TORCH_CHECK(call.size() == count, "a ", kernel, " call supplies ", count, " facts, got ",
                  call.size());
  Named named;
  for (std::size_t i = 0; i < call.size(); ++i) named.emplace_back(names[i], call[i]);
  return named;
}

}  // namespace

const DeviceFacts& device_facts(int device) {
  static std::mutex mu;
  static std::map<int, DeviceFacts> read;
  const std::lock_guard<std::mutex> hold(mu);
  const auto at = read.find(device);
  if (at != read.end()) return at->second;
  return read.emplace(device, read_device(device)).first->second;
}

template <typename K>
typename K::Descriptor descriptor_of(int device, const Named& call, std::string_view serving) {
  const DeviceFacts& facts = device_facts(device);
  const Planned<K> planned = describe<K>(kernel_device<K>(device), call, facts.model, serving);
  STD_TORCH_CHECK(planned.ok(), planned.refusal);
  return planned.descriptor;
}

template <typename K>
typename K::Descriptor checked_descriptor(const std::vector<std::int64_t>& words_, int device,
                                          std::string_view serving) {
  const Planned<K> planned = from_words<K>(words_, serving);
  STD_TORCH_CHECK(planned.ok(), planned.refusal);
  const std::vector<std::string> differs =
      device_differs<K>(planned.descriptor, kernel_device<K>(device));
  if (!differs.empty()) {
    std::string text;
    for (const std::string& fact : differs) text += " " + fact + ";";
    STD_TORCH_CHECK(false, "the descriptor was made for another device than ", device, ":", text,
                    " the device: ", device_facts(device).model);
  }
  return planned.descriptor;
}

template prefill_backward::Kernel::Descriptor checked_descriptor<prefill_backward::Kernel>(
    const std::vector<std::int64_t>&, int, std::string_view);
template produce_prefill_backward::Kernel::Descriptor
checked_descriptor<produce_prefill_backward::Kernel>(const std::vector<std::int64_t>&, int,
                                                     std::string_view);
template decode::Kernel::Descriptor descriptor_of<decode::Kernel>(int, const Named&,
                                                                  std::string_view);
template decode::Kernel::Descriptor checked_descriptor<decode::Kernel>(
    const std::vector<std::int64_t>&, int, std::string_view);
template prefill::Kernel::Descriptor descriptor_of<prefill::Kernel>(int, const Named&,
                                                                    std::string_view);
template prefill::Kernel::Descriptor checked_descriptor<prefill::Kernel>(
    const std::vector<std::int64_t>&, int, std::string_view);
template produce_decode::Kernel::Descriptor descriptor_of<produce_decode::Kernel>(int, const Named&,
                                                                                  std::string_view);
template produce_decode::Kernel::Descriptor checked_descriptor<produce_decode::Kernel>(
    const std::vector<std::int64_t>&, int, std::string_view);
template produce_prefill::Kernel::Descriptor descriptor_of<produce_prefill::Kernel>(
    int, const Named&, std::string_view);
template produce_prefill::Kernel::Descriptor checked_descriptor<produce_prefill::Kernel>(
    const std::vector<std::int64_t>&, int, std::string_view);

namespace {

//: the descriptor states `fact` as a point: the call's operands are that value
void same_fact(Interval stated, std::int64_t held, const std::string& fact) {
  STD_TORCH_CHECK(stated.point() && stated.lo == held, "the call's ", fact, " is ", held,
                  "; the descriptor states ", stated.lo,
                  " (the operands are not the descriptor's form)");
}

CarryShape checked_shape(const std::vector<int64_t>& widths, const std::vector<int64_t>& masked,
                         int64_t batch_terms, int64_t writers) {
  const auto shape = carry_shape(widths, masked, batch_terms, writers);
  STD_TORCH_CHECK(shape.levels,
                  "carry_plan takes one to four aligned widths (powers of two from 16 to 256), "
                  "two level masks and 1 to ",
                  kMaxReadTerms, " read terms per head");
  return shape;
}

void check_tokens(int64_t tokens) {
  STD_TORCH_CHECK(tokens > 0 && tokens <= std::numeric_limits<int32_t>::max(),
                  "carry_plan tokens must be a positive int32, got ", tokens);
}

StepShape checked_step(const std::vector<int64_t>& widths, const std::vector<int64_t>& masked,
                       int64_t batch_terms, int64_t writers, int64_t channels, int64_t hidden,
                       int64_t gains) {
  constexpr int max_channels = 2 * CarryLayout::kWide;
  STD_TORCH_CHECK(channels > 0 && channels <= max_channels && channels % 8 == 0,
                  "step value width must be a multiple of 8 from 8 to 128, got ", channels);
  const auto shape = checked_shape(widths, masked, batch_terms, writers);
  STD_TORCH_CHECK(ProduceLayout::valid_hidden(hidden),
                  "step hidden width must be a positive int32 multiple of 8");
  STD_TORCH_CHECK(gains >= 0 && gains <= shape.read_terms + 1, "invalid step gain count");
  return {shape, channels, hidden, gains};
}

}  // namespace

int64_t fsla_prefill_window(int64_t device) {
  const int window = prefill_window(kernel_device<prefill::Kernel>(static_cast<int>(device)));
  STD_TORCH_CHECK(window, "the device cannot fit the prefill window");
  return window;
}

int64_t carry_plan_bytes(int64_t device, std::vector<int64_t> widths, std::vector<int64_t> masked,
                         int64_t batch_terms, int64_t writers, int64_t tokens) {
  fsla_prefill_window(device);
  check_tokens(tokens);
  const auto bytes = checked_shape(widths, masked, batch_terms, writers).workspace(writers, tokens);
  STD_TORCH_CHECK(bytes, "carry_plan workspace exceeds int64 bytes");
  return bytes;
}

std::vector<int64_t> fsla_step_bytes(int64_t device, std::vector<int64_t> widths,
                                     std::vector<int64_t> masked, int64_t batch_terms,
                                     int64_t writers, int64_t channels, int64_t hidden,
                                     int64_t gains, int64_t tokens) {
  fsla_prefill_window(device);
  check_tokens(tokens);
  const auto step = checked_step(widths, masked, batch_terms, writers, channels, hidden, gains);
  const auto bytes = step.bytes(writers, tokens, widths);
  const auto sms = device_facts(static_cast<int>(device)).sms;
  return {bytes.workspace, bytes.inputs, step.fill_heads(width_bits(widths), sms),
          StepShape::kIntraTokens};
}

std::string fsla_call_facts(std::string kernel) {
  return with_kernel(kernel, [](auto k) {
    std::string out;
    for (std::string_view name : decltype(k)::call_fact_names)
      out += (out.empty() ? "" : ",") + std::string(name);
    return out;
  });
}

std::vector<int64_t> fsla_descriptor(std::string kernel, int64_t device, std::vector<int64_t> call,
                                     std::string serving) {
  return with_kernel(kernel, [&](auto k) {
    using K = decltype(k);
    const Named named =
        named_call(kernel, call, std::begin(K::call_fact_names), std::size(K::call_fact_names));
    return words<K>(descriptor_of<K>(static_cast<int>(device), named, serving));
  });
}

std::string fsla_owed_kernels(std::string kernel, int64_t device, std::vector<int64_t> call,
                              std::string serving) {
  return with_kernel(kernel, [&](auto k) {
    using K = decltype(k);
    const DeviceFacts& facts = device_facts(static_cast<int>(device));
    const Named named =
        named_call(kernel, call, std::begin(K::call_fact_names), std::size(K::call_fact_names));
    const Planned<K> planned =
        describe<K>(kernel_device<K>(static_cast<int>(device)), named, facts.model, serving);
    std::string out;
    for (const std::string& owed : planned.owed) out += (out.empty() ? "" : ",") + owed;
    return out;
  });
}

template <class R, class Descriptor>
static void check_producer(const Descriptor& d, const ProduceCall& call) {
  same_fact(R::levels(d), static_cast<std::int64_t>(call.widths.size()), "levels");
  const Interval stated[4] = {R::width_1(d), R::width_2(d), R::width_3(d), R::width_4(d)};
  for (std::size_t l = 0; l < 4; ++l)
    same_fact(stated[l], l < call.widths.size() ? call.widths[l] : 0,
              "level " + std::to_string(l + 1) + "'s width");
  same_fact(R::read_terms(d), call.read_terms, "read_terms");
  same_fact(R::write_heads(d), call.write_heads, "write heads");
  same_fact(R::hidden(d), call.hidden, "hidden width");
  same_fact(R::d_v(d), call.d_v, "d_v");
  same_fact(R::batch_terms(d), call.batch_terms, "batch terms");
  same_fact(R::solve_softmax(d), call.solves[0], "softmax solve");
  same_fact(R::solve_entmax_15(d), call.solves[1], "entmax 1.5 solve");
  same_fact(R::solve_entmax_2(d), call.solves[2], "entmax 2 solve");
  same_fact(R::copy_tied(d), call.tied, "tied copy");
}

ProducePrefillSelection select_produce_prefill(const std::vector<std::int64_t>& words, int device,
                                               const ProduceCall& call, std::int64_t tokens,
                                               bool save_for_backward) {
  using R = produce_prefill::Reader;
  const auto d = checked_descriptor<produce_prefill::Kernel>(words, device);
  check_producer<R>(d, call);
  same_fact(R::tokens(d), tokens, "tokens");
  same_fact(R::save_for_backward(d), save_for_backward, "save_for_backward");
  return {produce_prefill_arm(d).save_for_backward, R::l2_bytes(d).lo, R::sm_count(d).lo};
}

ProduceDecodeSelection select_produce_decode(const std::vector<std::int64_t>& words, int device,
                                             const ProduceCall& call) {
  using R = produce_decode::Reader;
  const auto d = checked_descriptor<produce_decode::Kernel>(words, device);
  check_producer<R>(d, call);
  return {produce_decode_arm(d).stamp, R::sm_count(d).lo};
}

}  // namespace fsla::plan
