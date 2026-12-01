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
void _mlir_ciface_diagonal_matmul(StridedMemRefType<float, 2>* res,
                                  StridedMemRefType<float, 2>* arg0,
                                  StridedMemRefType<float, 2>* arg1);

void _mlir_ciface_diagonal_matmul__encrypt__arg0(
    StridedMemRefType<float, 2>* res, StridedMemRefType<float, 2>* arg);

void _mlir_ciface_diagonal_matmul__decrypt__result0(
    StridedMemRefType<float, 2>* res, StridedMemRefType<float, 2>* arg);
}

// (12 x 16) secret times (16 x 20) plaintext, plus 0.5. No two dimensions are
// coprime, so this takes the diagonal kernel, not the bicyclic one.
TEST(DiagonalMatmulPlaintextTest, CiphertextTimesPlaintext) {
  constexpr int m = 12, n = 16, p = 20;
  std::vector<float> lhs(m * n), rhs(n * p);
  for (int i = 0; i < m; ++i)
    for (int k = 0; k < n; ++k) lhs[i * n + k] = (i + 2 * k) / 100.0;
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < p; ++j) rhs[k * p + j] = (k - j) / 100.0;

  std::vector<float> expected(m * p, 0.5);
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

  StridedMemRefType<float, 2> encLhs;
  _mlir_ciface_diagonal_matmul__encrypt__arg0(&encLhs, &lhsRef);
  HEIR_MSAN_UNPOISON(&encLhs, sizeof(StridedMemRefType<float, 2>));

  StridedMemRefType<float, 2> packedRes;
  _mlir_ciface_diagonal_matmul(&packedRes, &encLhs, &rhsRef);
  HEIR_MSAN_UNPOISON(&packedRes, sizeof(StridedMemRefType<float, 2>));

  StridedMemRefType<float, 2> outRef;
  _mlir_ciface_diagonal_matmul__decrypt__result0(&outRef, &packedRes);
  HEIR_MSAN_UNPOISON(&outRef, sizeof(StridedMemRefType<float, 2>));
  HEIR_MSAN_UNPOISON(outRef.basePtr, m * p * sizeof(float));

  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < p; ++j) {
      float actual = outRef.data[i * outRef.strides[0] + j * outRef.strides[1]];
      EXPECT_NEAR(expected[i * p + j], actual, 1e-3)
          << "mismatch at (" << i << ", " << j << ")";
    }
  }

  free(encLhs.basePtr);
  free(packedRes.basePtr);
  free(outRef.basePtr);
}
