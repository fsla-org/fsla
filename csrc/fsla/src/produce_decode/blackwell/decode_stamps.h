// Copyright 2026 Blake Bottum
// SPDX-License-Identifier: Apache-2.0
// The decode form's stamps: its sites, their names in a record and its warps' roles (docs/guides/blackwell/producer.md).
#pragma once

#include <cstdint>
#include <string>

namespace fsla::produce_decode::blackwell {

struct DecodeStamps {
  //: FIXED by the record's names below: a role's phases, the two hand-offs a warp waits at and the copies' issue.
  static constexpr std::uint32_t kEntry = 0, kSupply = 1, kProject = 2, kSolve = 3, kAwait = 4;
  static constexpr std::uint32_t kCopy = 16, kSums = 17;
  static constexpr std::uint32_t kCopies = 32;
  //: FIXED by a row's room: a tile's first units and a pass's first copies are stamped, beside the launch's marks.
  static constexpr int kUnits = 4, kCopiesStamped = 4;
  static constexpr std::uint32_t kCap = 2 * 2 + 2 + kUnits * (3 + 2 * kCopiesStamped);
  static constexpr int kProjectors = 3, kSupplyWarp = 3;

  template <class Record>
  static void declare(Record& rec) {
    rec.name(kEntry, "entry");
    rec.name(kSupply, "supply");
    rec.name(kProject, "project");
    rec.name(kSolve, "solve");
    rec.name(kAwait, "await");
    rec.name(kCopy, "copy");
    rec.name(kSums, "sums");
    rec.barrier("sums", kProjectors);
    rec.operation("copies", kCopies, "copy");
  }

  static std::string role(std::int64_t warp) {
    return warp < kProjectors ? "projector" : warp == kSupplyWarp ? "supply" : "solver";
  }
};

}  // namespace fsla::produce_decode::blackwell
