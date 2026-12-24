// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The decode step's entry: its operands checked, its arm selected and launched (docs/specs/kernels/decode/blackwell.md).
#include "decode/api.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "common/arch_runtime.cuh"
#include "common/arm_switch.cuh"
#include "common/select.cuh"
#include "common/state_page.cuh"
#include "decode/blackwell/launch.cuh"
#include "decode_selection.inc"
#include "plan/decode/contract.h"
#include "plan/decode_arms.h"
#include "plan/environment.h"

namespace fsla::decode {

FSLA_DEFINE_ARM_SET(DecodeArmSet, DECODE);

std::vector<std::vector<std::int64_t>> arms() { return DecodeArmSet::rows(); }

namespace {

using I64 = std::int64_t;
//: FIXED by the tile-major routing contract, a digit's largest byte and the four-wide reductions of a joint row.
constexpr int kRowTokens = 64, kDigits = 16, kDigitMost = 255, kRowPad = 4;
//: What a 32-bit index reaches, and the CTAs whose products with one another it holds.
constexpr I64 kAddressed = I64{1} << 32, kMostCtas = I64{1} << 16;

struct Operand {
  std::uintptr_t begin, end;
  const char* name;

  void disjoint(const Operand& other) const {
    STD_TORCH_CHECK(end <= other.begin || other.end <= begin, name, " overlaps ", other.name);
  }
};

Operand operand(const Tensor& tensor, int device, Dtype dtype, Shape expected, const char* name) {
  check_operand(tensor, dtype, device, name);
  const auto dims = tensor.sizes();
  STD_TORCH_CHECK(
      dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin()),
      name, " needs ", shape(expected), ", got ", shape(dims));
  const auto begin = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
  STD_TORCH_CHECK(begin % alignof(uint4) == 0, name, " requires a 16-byte aligned base");
  return {begin, begin + tensor.numel() * tensor.element_size(), name};
}

//: Each warp's share of a token's rows: a level's write, then its read terms, as many of them a warp as its lanes have chunks for.
unsigned jobs(blackwell::Arguments& args,
              const std::uint8_t* const (&rows)[2][plan::DecodeLayout::kMaxLevels],
              const float* const (&scales)[2][plan::DecodeLayout::kMaxLevels], const int* level,
              int depth, unsigned terms) {
  const auto byte = [](unsigned value) { return static_cast<std::uint8_t>(value); };
  const auto half = [](unsigned value) { return static_cast<std::uint16_t>(value); };
  unsigned count = 0;
  for (int place = 0; place < depth; ++place) {
    const int at = args.place.storage[place];
    const unsigned bits = args.place.shift[place], first = args.place.first[place];
    const auto add = [&](int side, unsigned planes, unsigned run, unsigned sets, unsigned scaled) {
      const unsigned set = side ? 1 + run : 0;
      const std::size_t lines = static_cast<std::size_t>(run) << bits;
      args.jobs[count++] = {
          rows[side][at] + lines * args.row_block_bytes,
          scales[side][at],
          {half(planes << bits),
           half(args.at.rows + (args.sets * first + (set << bits)) * blackwell::kChunkBytes),
           half(args.at.scales
                + (set * plan::DecodeLayout::kMaxLevels + static_cast<unsigned>(level[at]))
                      * sizeof(float)),
           byte(planes), byte(sets << bits)},
          byte(scaled),
          byte(bits),
          byte(set),
          byte(first),
          byte(static_cast<unsigned>(at))};
    };
    add(0, 1, 0, 1, 1);
    const unsigned most = static_cast<unsigned>(blackwell::kLanes) >> bits;
    for (unsigned run = 0; run < terms; run += most)
      add(1, terms, run, std::min(most, terms - run), run == 0 ? terms : 0);
  }
  return count;
}

//: The steps each warp has work in. A step over the pairs of sets that needs few warps deals its pairs to the ones left over.
void tasks(blackwell::Arguments& args) {
  constexpr unsigned kWarps = blackwell::kWarps, kLanes = blackwell::kLanes;
  const auto warps = [&](unsigned lanes) {
    return std::min((lanes + kLanes - 1) / kLanes, kWarps);
  };
  const unsigned digits = warps(args.digits), drops = warps(args.set_chunks);
  args.digits_step = kWarps / digits;
  args.drops_step = kWarps / drops;
  for (unsigned warp = 0; warp < kWarps; ++warp) {
    auto& task = args.tasks[warp];
    const auto has = [&](blackwell::Step step) {
      task.steps = static_cast<std::uint8_t>(task.steps | step);
    };
    const unsigned back = kWarps - 1 - warp;
    if (warp < args.job_count) has(blackwell::kRows);
    if (back == 0) has(blackwell::kValues);
    if (warp == blackwell::kSharer) has(blackwell::kShares);
    if (warp < digits) has(blackwell::kWords);
    task.digits_at = static_cast<std::uint8_t>(warp % digits);
    task.digits_pair = static_cast<std::uint8_t>(warp / digits);
    if (task.digits_pair < std::min(args.digits_step, args.pairs)) has(blackwell::kDigits);
    task.drops_at = static_cast<std::uint8_t>(back % drops);
    task.drops_pair = static_cast<std::uint8_t>(back / drops);
    if (task.drops_pair < std::min(args.drops_step, args.pairs)) has(blackwell::kDrops);
  }
}

}  // namespace

void run(Tensor out, Tensor state, Tensor joint, Tensor arrivals, std::vector<Tensor> read,
         std::vector<Tensor> write, std::vector<Tensor> read_scale, std::vector<Tensor> write_scale,
         Tensor values, double eps, I64 ctas, std::vector<I64> descriptor, bool dependent) {
  check_arch_table();
  STD_TORCH_CHECK(values.is_cuda(), "decode values must be CUDA");
  const auto device = values.get_device_index();
  const DeviceGuard guard(device);
  const auto facts = plan::checked_descriptor<plan::decode::Kernel>(descriptor, device, "decode");
  const auto call = plan::decode_call(facts);
  const std::size_t depth = call.arm.depth;
  STD_TORCH_CHECK(depth && read.size() == depth && write.size() == depth
                      && read_scale.size() == depth && write_scale.size() == depth,
                  "decode needs read and write digits and scales for each level");
  const auto dims = values.sizes();
  STD_TORCH_CHECK(
      dims.size() == 4 && dims[0] > 0 && dims[0] * dims[2] == call.heads,
      "decode values need [batch, 1, write heads, d_v] at the descriptor's write heads");
  const I64 batch = dims[0], heads = dims[2], planes = heads * call.read_terms;
  const state_page::Geometry page{static_cast<unsigned>(call.arm.channels)};
  const I64 atoms = I64{1} << (call.total_bits - plan::DecodeLayout::kAtomBits);
  //: Read-only inputs can share storage. Each writable view needs its own byte range.
  const std::array outputs{
      operand(out, device, Dtype::BFloat16, {batch, 1, heads, call.channels}, "decode output"),
      operand(state, device, Dtype::Byte, {call.heads, atoms, page.atom()}, "decode state"),
      operand(joint, device, Dtype::Float, {call.heads, call.arm.channels + kRowPad},
              "decode joint row"),
      operand(arrivals, device, Dtype::Int, {call.heads}, "decode arrivals")};
  for (std::size_t i = 0; i < outputs.size(); ++i)
    for (std::size_t j = 0; j < i; ++j) outputs[i].disjoint(outputs[j]);
  const auto input = [&](const Tensor& t, Dtype type, Shape shape, const char* name) {
    const auto range = operand(t, device, type, shape, name);
    for (const auto& output : outputs) output.disjoint(range);
  };
  input(values, Dtype::BFloat16, {batch, 1, heads, call.channels}, "decode values");

  blackwell::Arguments args{};
  //: All levels and both sides use the same tile height. A direct call may supply a full prefill tile.
  const I64 lines = write.front().dim() == 6 ? write.front().size(4) : 0;
  STD_TORCH_CHECK(lines == 1 || lines == kRowTokens,
                  "decode routing blocks require one or 64 token lines");
  args.row_block_bytes = static_cast<unsigned>(lines * kDigits);
  args.place = blackwell::Placement::of(call.bits, static_cast<int>(depth));
  const std::uint8_t* rows[2][plan::DecodeLayout::kMaxLevels]{};
  const float* scales[2][plan::DecodeLayout::kMaxLevels]{};
  for (std::size_t at = 0; at < depth; ++at) {
    const int level = call.level[at];
    const I64 blocks = (I64{1} << call.bits[at]) / kDigits;
    input(write[level], Dtype::Byte, {batch, heads, 1, blocks, lines, kDigits}, "decode write");
    input(read[level], Dtype::Byte, {batch, planes, 1, blocks, lines, kDigits}, "decode read");
    input(write_scale[level], Dtype::Float, {batch, heads, 1}, "decode write scale");
    input(read_scale[level], Dtype::Float, {batch, planes, 1}, "decode read scale");
    STD_TORCH_CHECK(batch * planes * blocks <= kAddressed,
                    "decode addresses a level's rows with 32 bits: ", batch * planes * blocks,
                    " lines pass them");
    rows[0][at] = write[level].const_data_ptr<std::uint8_t>();
    rows[1][at] = read[level].const_data_ptr<std::uint8_t>();
    scales[0][at] = write_scale[level].const_data_ptr<float>();
    scales[1][at] = read_scale[level].const_data_ptr<float>();
    args.bits[at] = call.bits[at];
  }
  args.values = static_cast<const __nv_bfloat16*>(values.const_data_ptr());
  args.state = state.mutable_data_ptr<std::uint8_t>();
  args.atom_bits = static_cast<unsigned>(call.total_bits - plan::DecodeLayout::kAtomBits);
  //: The live counts range from one to the widest level. Walk::enumerate needs
  //: a strict underestimate of 2^32 / n, including when n is a power of two.
  static constexpr auto kInverse = [] {
    std::array<unsigned, 1 << plan::DecodeLayout::kMostBits> inv{};
    for (std::size_t i = 0; i < inv.size(); ++i)
      inv[i] = static_cast<unsigned>((kAddressed - 1) / (i + 1));
    return inv;
  }();
  std::copy(kInverse.begin(), kInverse.end(), args.inverse);
  args.joint = joint.mutable_data_ptr<float>();
  args.arrivals = arrivals.mutable_data_ptr<int>();
  args.out = static_cast<__nv_bfloat16*>(out.mutable_data_ptr());
  args.unit = static_cast<float>(std::pow(kDigitMost, -static_cast<int>(depth)));
  args.eps = static_cast<float>(eps);
  args.heads = static_cast<unsigned>(call.heads);
  const I64 most = call.ctas(std::numeric_limits<int>::max());
  STD_TORCH_CHECK(ctas >= 0, "decode takes no negative CTA count");
  args.ctas = static_cast<unsigned>(ctas ? std::min(ctas, most) : call.ctas(card_of(device).sms));
  STD_TORCH_CHECK(args.ctas < kMostCtas, "decode takes at most ", kMostCtas - 1, " CTAs, got ",
                  args.ctas);
  args.quotient = args.heads / args.ctas;
  args.remainder = args.heads % args.ctas;
  args.reciprocal = static_cast<unsigned>(std::min(kAddressed / args.ctas, kAddressed - 1));
  args.head_inverse = static_cast<unsigned>(std::min(kAddressed / args.heads, kAddressed - 1));
  args.channels = static_cast<unsigned>(call.channels);
  args.sets = static_cast<unsigned>(call.read_terms) + 1;
  args.at = blackwell::Tables::of(args.place, args.sets, args.channels);
  args.pairs = (args.sets + 1) / 2;
  args.mask_row = args.pairs * 2 * static_cast<unsigned>(sizeof(std::uint32_t));
  args.digits = args.place.chunks << blackwell::kChunkBits;
  args.set_chunks = args.sets << args.place.stride_bits;
  args.job_count = jobs(args, rows, scales, call.level, static_cast<int>(depth), args.sets - 1);
  tasks(args);
  const auto stream = current_stream(device);
  arm_switch<DecodeArmSet>({call.arm.channels, call.arm.depth, call.arm.stamp}, [&](auto key) {
    using Row = decltype(key);
    FSLA_CUDA_CHECK((blackwell::launch<Row::values[0], Row::values[1], Row::values[2]>(
        args, dependent, stream)));
  });
}

}  // namespace fsla::decode
