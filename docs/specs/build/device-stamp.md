---
id: build/device-stamp
spec: The library's freshness is a fact the device returns: a one-thread kernel returns the digest of the source compiled in, asserted before any gate.
applies-to:
  - "csrc/fsla/src/common/build_stamp.cu"
  - "csrc/fsla/src/common/build_stamp.cuh"
---
## What

`csrc_build_stamp()` launches a one-thread kernel that returns `FSLA_CSRC_STAMP`, 60 bits of the sha256 of the
sources the build compiles: the files it declares the units compile from (`//csrc/fsla:stamped_sources`, every hand unit
and every source directory's headers), handed to `tools/csrc_stamp.py` as a list, each its path and its contents, with no
walk of a folder. The stamp's action writes that list beside its header (`//csrc/fsla:stamp_sources`), and the check
recomputes the digest from it, so a file that is no unit's source -- a test, a doc -- cannot move the stamp. The device writes it out of a constant the
translation unit compiled in, so it is a fact about the loaded fatbin, not the host process; an import path, a file hash
and an mtime are each one level too high. Every gate asserts it before it runs.

## Why

Approved by Blake (2026-12-01): the GPU returns a hash of the source baked in at compile time, so a stale binary -- the
failure this repository has met more than any other -- is caught.

Blake (2026-12-09), on what the digest is of: "do not not alraedy need to seelct the files that contribute to the
compilation in order to actually compile it? why not just reuse that seleciton?"
