#pragma once

// THE PLANNER'S HOST-FACING DECLARATIONS, as `csrc/fsla/fsla_api.cpp` binds them;
// see docs/specs/interface/descriptors.md

#include <cstdint>
#include <string>
#include <vector>

namespace fsla {
namespace plan {

std::string fsla_call_facts(std::string kernel);

//: a call's descriptor words and the kernels its owed descriptors withhold it from, for `serving` the kernel the descriptor is for (empty: the op's own call)
std::vector<int64_t> fsla_descriptor(std::string kernel, int64_t device, std::vector<int64_t> call,
                                     std::string serving);

std::string fsla_owed_kernels(std::string kernel, int64_t device, std::vector<int64_t> call,
                              std::string serving);

int64_t fsla_prefill_window(int64_t device);

int64_t carry_plan_bytes(int64_t device, std::vector<int64_t> widths, std::vector<int64_t> masked,
                         int64_t batch_terms, int64_t writers, int64_t tokens);

std::vector<int64_t> fsla_step_bytes(int64_t device, std::vector<int64_t> widths,
                                     std::vector<int64_t> masked, int64_t batch_terms,
                                     int64_t writers, int64_t channels, int64_t tokens);

std::vector<int64_t> fsla_step_policy(int64_t device, std::vector<int64_t> widths,
                                      std::vector<int64_t> masked, int64_t batch_terms,
                                      int64_t writers, int64_t channels, int64_t batch,
                                      int64_t length, int64_t limit);

std::vector<int64_t> fsla_segment_plan(int64_t length, int64_t max_tokens, int64_t max_heads,
                                       int64_t batch, int64_t heads, int64_t window);

}  // namespace plan
}  // namespace fsla
