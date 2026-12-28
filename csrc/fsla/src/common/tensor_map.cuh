// csrc/fsla/src/common/tensor_map.cuh -- THE HOST'S TENSOR MAPS: the driver's encoder, reached through the runtime once a process (no
// link to the driver library), and a 3-d map of a tensor in boxes, for a kernel's tensor copies (`stage_box_3d`). see docs/guides/atoms.md
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "common/torch_seam.cuh"

namespace fsla {

//: THE DRIVER'S ENCODER, reached through the runtime once a process
using TensorMapEncode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                                     const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                                     const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                     CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline TensorMapEncode tensor_map_encoder() {
  static const TensorMapEncode kEncode = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult found{};
    FSLA_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000,
                                                     cudaEnableDefault, &found));
    STD_TORCH_CHECK(found == cudaDriverEntryPointSuccess && fn != nullptr,
                    "the driver's cuTensorMapEncodeTiled is not reachable");
    return reinterpret_cast<TensorMapEncode>(fn);
  }();
  return kEncode;
}

//: A 3-D MAP of the tensor at `base`, dims `{d0, d1, d2}` (d0 fastest) of `element` bytes each, in boxes `{b0, b1, b2}`, past every
//: edge zeros, into `out` (a kernel's 128-byte map)
inline void encode_map_3d(void* out, CUtensorMapDataType type, int element, void* base, int64_t d0,
                          int64_t d1, int64_t d2, int b0, int b1, CUtensorMapSwizzle swizzle,
                          int b2 = 1, cuuint64_t pitch = 0) {
  static_assert(sizeof(CUtensorMap) == 128, "a kernel's map is the driver's");
  const cuuint64_t dims[3] = {static_cast<cuuint64_t>(d0), static_cast<cuuint64_t>(d1),
                              static_cast<cuuint64_t>(d2)};
  const cuuint64_t strides[2] = {dims[0] * element, pitch ? pitch : dims[1] * dims[0] * element};
  const cuuint32_t boxes[3] = {static_cast<cuuint32_t>(b0), static_cast<cuuint32_t>(b1),
                               static_cast<cuuint32_t>(b2)};
  const cuuint32_t steps[3] = {1, 1, 1};
  const CUresult r =
      tensor_map_encoder()(static_cast<CUtensorMap*>(out), type, 3, base, dims, strides, boxes,
                           steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  STD_TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled refused a map: ", static_cast<int>(r));
}

//: A 4-D MAP of the tensor at `base`: dims `dims` (the first fastest) of `element` bytes, each later dim `strides` bytes apart, in
//: boxes `boxes`, past every edge zeros, into `out`: a view of the caller's tensor, a dim cut in two or a dim of one added
inline void encode_map_4d(void* out, CUtensorMapDataType type, void* base,
                          const std::int64_t (&dims)[4], const std::int64_t (&strides)[3],
                          const int (&boxes)[4], CUtensorMapSwizzle swizzle) {
  cuuint64_t extent[4], apart[3];
  cuuint32_t box[4];
  for (int i = 0; i < 4; ++i) {
    extent[i] = static_cast<cuuint64_t>(dims[i]);
    box[i] = static_cast<cuuint32_t>(boxes[i]);
    if (i < 3) apart[i] = static_cast<cuuint64_t>(strides[i]);
  }
  const cuuint32_t steps[4] = {1, 1, 1, 1};
  const CUresult r =
      tensor_map_encoder()(static_cast<CUtensorMap*>(out), type, 4, base, extent, apart, box, steps,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                           CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  STD_TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled refused a map: ", static_cast<int>(r));
}

}  // namespace fsla
