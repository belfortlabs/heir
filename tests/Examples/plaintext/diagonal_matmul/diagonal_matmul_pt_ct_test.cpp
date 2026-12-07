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
void _mlir_ciface_diagonal_matmul_pt_ct(StridedMemRefType<float, 2>* res,
                                        StridedMemRefType<float, 2>* arg0,
                                        StridedMemRefType<float, 2>* arg1);

void _mlir_ciface_diagonal_matmul_pt_ct__encrypt__arg1(
    StridedMemRefType<float, 2>* res, StridedMemRefType<float, 2>* arg);

void _mlir_ciface_diagonal_matmul_pt_ct__decrypt__result0(
    StridedMemRefType<float, 2>* res, StridedMemRefType<float, 2>* arg);
}

// (6 x 8) plaintext times (8 x 10) secret. No two dimensions are coprime.
TEST(DiagonalMatmulPlaintextTest, PlaintextTimesCiphertext) {
  constexpr int m = 6, n = 8, p = 10;
  std::vector<float> lhs(m * n), rhs(n * p);
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < n; ++k) lhs[i * n + k] = (3 * i - k) / 100.0;
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < p; ++j) rhs[k * p + j] = (k + j) / 100.0;

  std::vector<float> expected(m * p, 0.0);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < p; ++j)
      for (int k = 0; k < n; ++k)
        expected[i * p + j] += lhs[i * n + k] * rhs[k * p + j];

  int64_t lhsSizes[2] = {m, n};
  int64_t lhsStrides[2] = {n, 1};
  StridedMemRefType<float, 2> lhsRef(lhs.data(), lhs.data(), 0, lhsSizes,
                                     lhsStrides);
  int64_t rhsSizes[2] = {n, p};
  int64_t rhsStrides[2] = {p, 1};
  StridedMemRefType<float, 2> rhsRef(rhs.data(), rhs.data(), 0, rhsSizes,
                                     rhsStrides);

  StridedMemRefType<float, 2> encRhs;
  _mlir_ciface_diagonal_matmul_pt_ct__encrypt__arg1(&encRhs, &rhsRef);
  HEIR_MSAN_UNPOISON(&encRhs, sizeof(StridedMemRefType<float, 2>));

  StridedMemRefType<float, 2> packedRes;
  _mlir_ciface_diagonal_matmul_pt_ct(&packedRes, &lhsRef, &encRhs);
  HEIR_MSAN_UNPOISON(&packedRes, sizeof(StridedMemRefType<float, 2>));

  StridedMemRefType<float, 2> outRef;
  _mlir_ciface_diagonal_matmul_pt_ct__decrypt__result0(&outRef, &packedRes);
  HEIR_MSAN_UNPOISON(&outRef, sizeof(StridedMemRefType<float, 2>));
  HEIR_MSAN_UNPOISON(outRef.basePtr, m * p * sizeof(float));

  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < p; ++j) {
      float actual = outRef.data[i * outRef.strides[0] + j * outRef.strides[1]];
      EXPECT_NEAR(expected[i * p + j], actual, 1e-3)
          << "mismatch at (" << i << ", " << j << ")";
    }
  }

  free(encRhs.basePtr);
  free(packedRes.basePtr);
  free(outRef.basePtr);
}
