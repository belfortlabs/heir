#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "gtest/gtest.h"  // from @googletest
#include "tests/llvm_runner/memref_types.h"

template <std::size_t N>
using Tensor = StridedMemRefType<float, N>;

extern "C" {
void _mlir_ciface_max_pool(Tensor<4>* res, Tensor<4>* x);
void _mlir_ciface_max_pool_1d(Tensor<3>* res, Tensor<3>* x);
void _mlir_ciface_max_pool_stride_1(Tensor<4>* res, Tensor<4>* x);
void _mlir_ciface_max_pool_5x5(Tensor<4>* res, Tensor<4>* x);
}

namespace {

// Element `index` in row-major order. The result may be a view of a larger
// buffer, so its strides are followed.
template <std::size_t N>
float element(const Tensor<N>& tensor, int64_t index) {
  int64_t position = tensor.offset;
  for (int64_t dim = N - 1; dim >= 0; --dim) {
    position += (index % tensor.sizes[dim]) * tensor.strides[dim];
    index /= tensor.sizes[dim];
  }
  return tensor.data[position];
}

// The decomposition is run without the homomorphic pipeline, so its maxima
// are exact. The input is negative everywhere, which a zero padded max pool
// would get wrong at the border.
TEST(DecomposeMaxPoolTest, MatchesReference) {
  std::mt19937 rng(21);
  std::uniform_real_distribution<float> dist(-2.0, -1.0);
  std::vector<float> x(2 * 8 * 8);
  for (float& v : x) v = dist(rng);

  std::vector<float> expected;
  for (int64_t c = 0; c < 2; ++c)
    for (int64_t i = 0; i < 4; ++i)
      for (int64_t j = 0; j < 4; ++j) {
        float best = -std::numeric_limits<float>::infinity();
        for (int64_t u = 0; u < 3; ++u)
          for (int64_t v = 0; v < 3; ++v) {
            int64_t r = 2 * i + u - 1;
            int64_t s = 2 * j + v - 1;
            if (r < 0 || r >= 8 || s < 0 || s >= 8) continue;
            best = std::max(best, x[(c * 8 + r) * 8 + s]);
          }
        expected.push_back(best);
      }

  int64_t shape[4] = {1, 2, 8, 8};
  int64_t strides[4] = {128, 64, 8, 1};
  Tensor<4> xRef(x.data(), x.data(), 0, shape, strides);
  Tensor<4> out;
  _mlir_ciface_max_pool(&out, &xRef);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(element(out, i), expected[i], 1e-5) << "at element " << i;
  }
}

TEST(DecomposeMaxPoolTest, OneWindowDimension) {
  std::mt19937 rng(22);
  std::uniform_real_distribution<float> dist(-2.0, -1.0);
  std::vector<float> x(2 * 8);
  for (float& v : x) v = dist(rng);

  std::vector<float> expected;
  for (int64_t c = 0; c < 2; ++c)
    for (int64_t i = 0; i < 4; ++i) {
      float best = -std::numeric_limits<float>::infinity();
      for (int64_t u = 0; u < 3; ++u) {
        int64_t r = 2 * i + u - 1;
        if (r < 0 || r >= 8) continue;
        best = std::max(best, x[c * 8 + r]);
      }
      expected.push_back(best);
    }

  int64_t shape[3] = {1, 2, 8};
  int64_t strides[3] = {16, 8, 1};
  Tensor<3> xRef(x.data(), x.data(), 0, shape, strides);
  Tensor<3> out;
  _mlir_ciface_max_pool_1d(&out, &xRef);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(element(out, i), expected[i], 1e-5) << "at element " << i;
  }
}

// Runs `pool`, a max pool with stride 1 and a square window of `kernel` on
// two channels of 6x6 with `pad` elements of padding on every side.
void expectStrideOnePool(void (*pool)(Tensor<4>*, Tensor<4>*), int64_t kernel,
                         int64_t pad, int64_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-2.0, -1.0);
  std::vector<float> x(2 * 6 * 6);
  for (float& v : x) v = dist(rng);

  std::vector<float> expected;
  for (int64_t c = 0; c < 2; ++c)
    for (int64_t i = 0; i < 6; ++i)
      for (int64_t j = 0; j < 6; ++j) {
        float best = -std::numeric_limits<float>::infinity();
        for (int64_t u = 0; u < kernel; ++u)
          for (int64_t v = 0; v < kernel; ++v) {
            int64_t r = i + u - pad;
            int64_t s = j + v - pad;
            if (r < 0 || r >= 6 || s < 0 || s >= 6) continue;
            best = std::max(best, x[(c * 6 + r) * 6 + s]);
          }
        expected.push_back(best);
      }

  int64_t shape[4] = {1, 2, 6, 6};
  int64_t strides[4] = {72, 36, 6, 1};
  Tensor<4> xRef(x.data(), x.data(), 0, shape, strides);
  Tensor<4> out;
  pool(&out, &xRef);
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(element(out, i), expected[i], 1e-5) << "at element " << i;
  }
}

// The padded tensor is larger than the result here, and the tap at window
// position 0 reads it from its start.
TEST(DecomposeMaxPoolTest, StrideOne) {
  expectStrideOnePool(_mlir_ciface_max_pool_stride_1, 3, 1, 23);
}

TEST(DecomposeMaxPoolTest, StrideOneFiveByFive) {
  expectStrideOnePool(_mlir_ciface_max_pool_5x5, 5, 2, 24);
}

}  // namespace
