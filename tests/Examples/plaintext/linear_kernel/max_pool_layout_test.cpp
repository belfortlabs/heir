#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "gtest/gtest.h"  // from @googletest
#include "tests/llvm_runner/memref_types.h"

using Ct = StridedMemRefType<float, 2>;
using Tensor = StridedMemRefType<float, 4>;

extern "C" {
void _mlir_ciface_max_pool_stride_1(Ct* res, Ct* x);
void _mlir_ciface_max_pool_stride_1__encrypt__arg0(Ct* res, Tensor* arg);
void _mlir_ciface_max_pool_stride_1__decrypt__result0(Tensor* res, Ct* arg);

void _mlir_ciface_max_pool_stride_2(Ct* res, Ct* x);
void _mlir_ciface_max_pool_stride_2__encrypt__arg0(Ct* res, Tensor* arg);
void _mlir_ciface_max_pool_stride_2__decrypt__result0(Tensor* res, Ct* arg);

void _mlir_ciface_max_pool_unpadded(Ct* res, Ct* x);
void _mlir_ciface_max_pool_unpadded__encrypt__arg0(Ct* res, Tensor* arg);
void _mlir_ciface_max_pool_unpadded__decrypt__result0(Tensor* res, Ct* arg);
}

namespace {

// The inputs are in [-1.25, -1], so a pool that read its padding as zero
// would be off by at least one at the border. The maxima are polynomial
// approximations, which the tolerance allows for.
constexpr float kTolerance = 0.05;

std::vector<float> randomInput(int64_t seed, int64_t size) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.25, -1.0);
  std::vector<float> x(2 * size * size);
  for (float& v : x) v = dist(rng);
  return x;
}

// Reference max pool over two channels of `size` x `size`, where padding
// never wins.
std::vector<float> maxPool(const std::vector<float>& x, int64_t size,
                           int64_t kernel, int64_t stride, int64_t pad) {
  int64_t outSize = (size + 2 * pad - kernel) / stride + 1;
  std::vector<float> y;
  for (int64_t c = 0; c < 2; ++c)
    for (int64_t i = 0; i < outSize; ++i)
      for (int64_t j = 0; j < outSize; ++j) {
        float best = -std::numeric_limits<float>::infinity();
        for (int64_t u = 0; u < kernel; ++u)
          for (int64_t v = 0; v < kernel; ++v) {
            int64_t r = stride * i + u - pad;
            int64_t s = stride * j + v - pad;
            if (r < 0 || r >= size || s < 0 || s >= size) continue;
            best = std::max(best, x[(c * size + r) * size + s]);
          }
        y.push_back(best);
      }
  return y;
}

Tensor view(std::vector<float>& x, int64_t size) {
  int64_t shape[4] = {1, 2, size, size};
  int64_t strides[4] = {2 * size * size, size * size, size, 1};
  return Tensor(x.data(), x.data(), 0, shape, strides);
}

void expectNear(const Tensor& actual, const std::vector<float>& expected) {
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(actual.data[actual.offset + i], expected[i], kTolerance)
        << "at element " << i;
  }
}

TEST(MaxPoolLayoutTest, StrideOnePadded) {
  std::vector<float> x = randomInput(31, 6);
  Tensor xRef = view(x, 6);
  Ct enc, res;
  Tensor out;
  _mlir_ciface_max_pool_stride_1__encrypt__arg0(&enc, &xRef);
  _mlir_ciface_max_pool_stride_1(&res, &enc);
  _mlir_ciface_max_pool_stride_1__decrypt__result0(&out, &res);
  expectNear(out, maxPool(x, 6, 3, 1, 1));
}

TEST(MaxPoolLayoutTest, StrideTwoPadded) {
  std::vector<float> x = randomInput(32, 8);
  Tensor xRef = view(x, 8);
  Ct enc, res;
  Tensor out;
  _mlir_ciface_max_pool_stride_2__encrypt__arg0(&enc, &xRef);
  _mlir_ciface_max_pool_stride_2(&res, &enc);
  _mlir_ciface_max_pool_stride_2__decrypt__result0(&out, &res);
  expectNear(out, maxPool(x, 8, 3, 2, 1));
}

TEST(MaxPoolLayoutTest, Unpadded) {
  std::vector<float> x = randomInput(33, 8);
  Tensor xRef = view(x, 8);
  Ct enc, res;
  Tensor out;
  _mlir_ciface_max_pool_unpadded__encrypt__arg0(&enc, &xRef);
  _mlir_ciface_max_pool_unpadded(&res, &enc);
  _mlir_ciface_max_pool_unpadded__decrypt__result0(&out, &res);
  expectNear(out, maxPool(x, 8, 2, 2, 0));
}

}  // namespace
