// THE CARRY, its entry point -- docs/specs/kernels/carry.md
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "common/torch_seam.cuh"

namespace fsla {
namespace carry {

//: THE CARRY OF A CALL: the planning launch, then the carry dependent on it, each launch's arm its matcher's over the call's `descriptor` (the prefill's,
//: as words). Built so far: the skeleton and the supply -- the folds and the readout are stubs, so `num`, `den` and the state's planes are checked and left as
//: they are, and `dump` (the supply's test alone) takes each ring's slots as its first consumer saw them -- see docs/specs/kernels/carry.md
void carry(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
           const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
           const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
           const Tensor& values, const Tensor& density, int64_t inner,
           const std::vector<int64_t>& order, const std::optional<Tensor>& state_in,
           const std::optional<Tensor>& state_out, Tensor& workspace, Tensor& num, Tensor& den,
           const std::vector<int64_t>& descriptor, const std::optional<Tensor>& dump);

//: THE CARRY'S KERNEL ALONE: the same call over a `workspace` a planning launch of it already wrote (`carry_plan`), so the one launch is the carry's --
//: what the kernel's own time and sessions launch (docs/guides/floors.md#a-kernels-measurements)
void carry_launch(const std::vector<Tensor>& masks, const std::vector<int64_t>& slots,
                  const std::vector<Tensor>& read_rows, const std::vector<Tensor>& write_rows,
                  const std::vector<Tensor>& write_scales, const std::vector<int64_t>& widths,
                  const Tensor& values, const Tensor& density, int64_t inner,
                  const std::vector<int64_t>& order, const std::optional<Tensor>& state_in,
                  const std::optional<Tensor>& state_out, Tensor& workspace, Tensor& num,
                  Tensor& den, const std::vector<int64_t>& descriptor,
                  const std::optional<Tensor>& dump);

//: THE ARMS THIS BINARY CARRIES, a row `(levels, share, window, state, stamp)` each -- see docs/rules/kernels/uniform-switch.md
std::vector<std::vector<int64_t>> fsla_carry_arms();

}  // namespace carry
}  // namespace fsla
