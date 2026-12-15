// the extension's freshness fact -- see docs/specs/build/device-stamp.md
#pragma once

#include <cstdint>

namespace fsla {

int64_t csrc_build_stamp();  // the csrc content hash, read back off the device

}  // namespace fsla
