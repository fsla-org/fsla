// THE CARRY'S STAMPS, the host's half: the sites its phase stamps name, their names and each warp's role in a record
// (docs/specs/measurement/stamps.md, docs/specs/kernels/carry.md#the-stamps). The kernel (carry_kernel.cuh) stamps; a record reads it by these.
#pragma once

#include <cstdint>
#include <string>

#include "common/stamp_rows.cuh"

namespace fsla {
namespace carry {
namespace sites {

//: a warp's phase begins at its site's stamp and ends at its next. A SUPPLY WARP: a tile's list, its wait at a slot's empty edge, a slot's close, and
//: the rest of the call past the stamped windows; A CONSUMER: its wait at a slot's full edge and its take of the slot; EVERY ROLE: the windows
//: before the stamped ones from its body's start (`head`), a fold its state's load and store (`entry`, `exit`), and at detail a fold's
//: slot in its parts (`kF1` to `kF3`); a fold its wait at the image's read edge and its publish (`kImage`,
//: `kPublish`)
enum Site : std::uint32_t {
  kList = 1,
  kEmpty,
  kClose,
  kRest,
  kFull,
  kTake,
  kD1,
  kD2,
  kD3,
  kD4,
  kD5,
  kD6,
  kD7,
  kHead,
  kEntry,
  kExit,
  kF1,
  kF2,
  kF3,
  kImage,
  kPublish
};

//: FIXED by the launch shape (carry_kernel.cuh): warps 0-7 the two folds, 8-11 the readout, 12-15 the supply
inline std::string role_of(std::int64_t warp) {
  return warp < 8 ? "fold" : warp < 12 ? "read" : "supply";
}

inline void declare(warpline::host::Record& rec) {
  rec.name(kList, "list");
  rec.name(kEmpty, "wait empty");
  rec.name(kClose, "close");
  rec.name(kRest, "rest");
  rec.name(kFull, "wait full");
  rec.name(kTake, "take");
  rec.name(kHead, "head");
  rec.name(kEntry, "entry");
  rec.name(kExit, "exit");
  rec.name(kD1, "list: staged and waited");
  rec.name(kD2, "list: ranks");
  rec.name(kD3, "list: stores");
  rec.name(kD4, "close: slot inputs");
  rec.name(kD5, "close: routing and scales");
  rec.name(kD6, "close: scales");
  rec.name(kD7, "close: word and fence");
  rec.name(kF1, "slot: blocks and factors");
  rec.name(kF2, "slot: steps");
  rec.name(kF3, "slot: release");
  rec.name(kImage, "wait image");
  rec.name(kPublish, "publish");
}

}  // namespace sites
}  // namespace carry
}  // namespace fsla
