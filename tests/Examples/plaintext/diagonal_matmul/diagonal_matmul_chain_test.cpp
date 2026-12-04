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
void _mlir_ciface_diagonal_matmul_chain(StridedMemRefType<float, 2>* res,
                                        StridedMemRefType<float, 2>* arg0,
                                        StridedMemRefType<float, 2>* arg1,
                                        StridedMemRefType<float, 2>* arg2);

void _mlir_ciface_diagonal_matmul_chain__encrypt__arg0(
    StridedMemRefType<float, 2>* res, StridedMemRefType<float, 2>* arg);

void _mlir_ciface_diagonal_matmul_chain__decrypt__result0(
    StridedMemRefType<float, 2>* res, StridedMemRefType<float, 2>* arg);
}

// ((8 x 12) secret * (12 x 6)) * (6 x 4): the first result feeds the second
// matmul in the layout the first one produces.
TEST(DiagonalMatmulPlaintextTest, Chain) {
  constexpr int m = 8, n = 12, h = 6, p = 4;
  std::vector<float> x(m * n), w1(n * h), w2(h * p);
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < n; ++k) x[i * n + k] = (i - k) / 10.0;
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < h; ++j) w1[k * h + j] = (k + 2 * j) / 100.0;
  for (int j = 0; j < h; ++j)
    for (int l = 0; l < p; ++l) w2[j * p + l] = (j - 3 * l) / 10.0;

  std::vector<float> y(m * h, 0.0), expected(m * p, 0.0);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < h; ++j)
      for (int k = 0; k < n; ++k) y[i * h + j] += x[i * n + k] * w1[k * h + j];
  for (int i = 0; i < m; ++i)
    for (int l = 0; l < p; ++l)
      for (int j = 0; j < h; ++j)
        expected[i * p + l] += y[i * h + j] * w2[j * p + l];

  int64_t xSizes[2] = {m, n};
  int64_t xStrides[2] = {n, 1};
  StridedMemRefType<float, 2> xRef(x.data(), x.data(), 0, xSizes, xStrides);
  int64_t w1Sizes[2] = {n, h};
  int64_t w1Strides[2] = {h, 1};
  StridedMemRefType<float, 2> w1Ref(w1.data(), w1.data(), 0, w1Sizes,
                                    w1Strides);
  int64_t w2Sizes[2] = {h, p};
  int64_t w2Strides[2] = {p, 1};
  StridedMemRefType<float, 2> w2Ref(w2.data(), w2.data(), 0, w2Sizes,
                                    w2Strides);

  StridedMemRefType<float, 2> encX;
  _mlir_ciface_diagonal_matmul_chain__encrypt__arg0(&encX, &xRef);
  HEIR_MSAN_UNPOISON(&encX, sizeof(StridedMemRefType<float, 2>));

  StridedMemRefType<float, 2> packedRes;
  _mlir_ciface_diagonal_matmul_chain(&packedRes, &encX, &w1Ref, &w2Ref);
  HEIR_MSAN_UNPOISON(&packedRes, sizeof(StridedMemRefType<float, 2>));

  StridedMemRefType<float, 2> outRef;
  _mlir_ciface_diagonal_matmul_chain__decrypt__result0(&outRef, &packedRes);
  HEIR_MSAN_UNPOISON(&outRef, sizeof(StridedMemRefType<float, 2>));
  HEIR_MSAN_UNPOISON(outRef.basePtr, m * p * sizeof(float));

  for (int i = 0; i < m; ++i) {
    for (int l = 0; l < p; ++l) {
      float actual = outRef.data[i * outRef.strides[0] + l * outRef.strides[1]];
      EXPECT_NEAR(expected[i * p + l], actual, 1e-3)
          << "mismatch at (" << i << ", " << l << ")";
    }
  }

  free(encX.basePtr);
  free(packedRes.basePtr);
  free(outRef.basePtr);
}
