#include <cstdint>
#include <cstdlib>
#include <vector>

#include "gtest/gtest.h"  // from @googletest
#include "tests/llvm_runner/memref_types.h"

#if defined(__has_feature)
#if __has_feature(memory_sanitizer)
#include <sanitizer/msan_interface.h>
#define HEIR_MSAN_UNPOISON(p, s) __msan_unpoison((p), (s))
#else
#define HEIR_MSAN_UNPOISON(p, s)
#endif
#else
#define HEIR_MSAN_UNPOISON(p, s)
#endif

extern "C" {
void _mlir_ciface_expand_shape_split(StridedMemRefType<float, 2>* res,
                                     StridedMemRefType<float, 2>* arg0);

void _mlir_ciface_expand_shape_split__encrypt__arg0(
    StridedMemRefType<float, 2>* res, StridedMemRefType<float, 2>* arg);

void _mlir_ciface_expand_shape_split__decrypt__result0(
    StridedMemRefType<float, 2>* res, StridedMemRefType<float, 2>* arg);
}

TEST(ExpandShapeSplitTest, ReadsEachElementFromItsRowMajorSource) {
  std::vector<float> input(12);
  for (int k = 0; k < 12; ++k) input[k] = (k + 1) / 10.0f;

  // result[i] = sum_j input[4i + j] * weight(i, j), weight(i, j) = 4i + j + 1.
  std::vector<float> expected(3, 0.0f);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 4; ++j)
      expected[i] += input[4 * i + j] * static_cast<float>(4 * i + j + 1);

  int64_t sizes[2] = {1, 12};
  int64_t strides[2] = {12, 1};
  StridedMemRefType<float, 2> inputRef(input.data(), input.data(), 0, sizes,
                                       strides);

  StridedMemRefType<float, 2> packedArg;
  _mlir_ciface_expand_shape_split__encrypt__arg0(&packedArg, &inputRef);
  HEIR_MSAN_UNPOISON(&packedArg, sizeof(StridedMemRefType<float, 2>));

  StridedMemRefType<float, 2> packedRes;
  _mlir_ciface_expand_shape_split(&packedRes, &packedArg);
  HEIR_MSAN_UNPOISON(&packedRes, sizeof(StridedMemRefType<float, 2>));

  StridedMemRefType<float, 2> outRef;
  _mlir_ciface_expand_shape_split__decrypt__result0(&outRef, &packedRes);
  HEIR_MSAN_UNPOISON(&outRef, sizeof(StridedMemRefType<float, 2>));
  HEIR_MSAN_UNPOISON(outRef.basePtr, 3 * sizeof(float));

  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(expected[i], outRef.basePtr[i], 1e-4) << "result " << i;
  }

  free(packedArg.basePtr);
  free(packedRes.basePtr);
  free(outRef.basePtr);
}
