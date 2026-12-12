#include <algorithm>
#include <cmath>
#include <cstdint>

#include "gmock/gmock.h"  // from @googletest
#include "gtest/gtest.h"  // from @googletest
#include "lib/Utils/Approximation/Chebyshev.h"
#include "lib/Utils/Polynomial/Polynomial.h"
#include "llvm/include/llvm/ADT/APFloat.h"   // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace approximation {
namespace {

using ::llvm::APFloat;
using polynomial::FloatPolynomial;
using ::testing::DoubleEq;
using ::testing::DoubleNear;
using ::testing::ElementsAre;

TEST(ChebyshevTest, TestGetChebyshevPointsSingle) {
  SmallVector<APFloat> chebPts;
  int64_t n = 1;
  getChebyshevPoints(n, chebPts);
  EXPECT_THAT(chebPts, ElementsAre(APFloat(0.)));
}

TEST(ChebyshevTest, TestGetChebyshevPoints5) {
  SmallVector<APFloat> chebPts;
  int64_t n = 5;
  getChebyshevPoints(n, chebPts);
  EXPECT_THAT(chebPts, ElementsAre(APFloat(-1.0), APFloat(-0.7071067811865475),
                                   APFloat(0.0), APFloat(0.7071067811865475),
                                   APFloat(1.0)));
}

TEST(ChebyshevTest, TestGetChebyshevPoints9) {
  SmallVector<APFloat> chebPts;
  int64_t n = 9;
  getChebyshevPoints(n, chebPts);
  EXPECT_THAT(chebPts, ElementsAre(APFloat(-1.0), APFloat(-0.9238795325112867),
                                   APFloat(-0.7071067811865475),
                                   APFloat(-0.3826834323650898), APFloat(0.0),
                                   APFloat(0.3826834323650898),
                                   APFloat(0.7071067811865475),
                                   APFloat(0.9238795325112867), APFloat(1.0)));
}

TEST(ChebyshevTest, TestGetChebyshevPolynomials) {
  SmallVector<FloatPolynomial> chebPolys;
  int64_t n = 9;
  chebPolys.reserve(n);
  polynomial::ChebyshevPolynomial::getChebyshevPolynomials(n, chebPolys);
  EXPECT_THAT(
      chebPolys,
      ElementsAre(
          FloatPolynomial::fromCoefficients({1.}),
          FloatPolynomial::fromCoefficients({0., 1.}),
          FloatPolynomial::fromCoefficients({-1., 0., 2.}),
          FloatPolynomial::fromCoefficients({0., -3., 0., 4.}),
          FloatPolynomial::fromCoefficients({1., 0., -8., 0., 8.}),
          FloatPolynomial::fromCoefficients({0., 5., 0., -20., 0., 16.}),
          FloatPolynomial::fromCoefficients({-1., 0., 18., 0., -48., 0., 32.}),
          FloatPolynomial::fromCoefficients(
              {0., -7., 0., 56., 0., -112., 0., 64.}),
          FloatPolynomial::fromCoefficients(
              {1., 0., -32., 0., 160., 0., -256., 0., 128.})));
}

TEST(ChebyshevTest, TestChebyshevToMonomial) {
  // 1 (1) - 1 (-1 + 2x^2) + 2 (-3x + 4x^3)
  SmallVector<APFloat> chebCoeffs = {APFloat(1.0), APFloat(0.0), APFloat(-1.0),
                                     APFloat(2.0)};
  polynomial::ChebyshevPolynomial chebPoly =
      polynomial::ChebyshevPolynomial(chebCoeffs);
  // 2 - 6 x - 2 x^2 + 8 x^3
  FloatPolynomial expected =
      FloatPolynomial::fromCoefficients({2.0, -6.0, -2.0, 8.0});
  FloatPolynomial actual = chebPoly.toStandardBasis();
  EXPECT_EQ(actual, expected);
}

TEST(ChebyshevTest, TestInterpolateChebyshevExpDegree3) {
  // degree 3 implies we need 4 points.
  SmallVector<APFloat> chebPts = {APFloat(-1.0), APFloat(-0.5), APFloat(0.5),
                                  APFloat(1.0)};
  SmallVector<APFloat> expVals;
  expVals.reserve(chebPts.size());
  for (const APFloat& pt : chebPts) {
    expVals.push_back(APFloat(std::exp(pt.convertToDouble())));
  }

  SmallVector<APFloat> actual;
  interpolateChebyshev(expVals, actual);

  EXPECT_THAT(actual[0].convertToDouble(), DoubleEq(1.2661108550760016));
  EXPECT_THAT(actual[1].convertToDouble(), DoubleEq(1.1308643327583656));
  EXPECT_THAT(actual[2].convertToDouble(), DoubleEq(0.276969779739242));
  // This test is slightly off from what numpy produces (up to ~10^{-15}), not
  // sure why.
  // EXPECT_THAT(actual[3].convertToDouble(), DoubleEq(0.04433686088543568));
  //
  // This is also slightly off from what is produced on MacOS platforms by the
  // same code. EXPECT_THAT(actual[3].convertToDouble(),
  // DoubleEq(0.044336860885435571));
  //
  // EXPECT_THAT(actual[3].convertToDouble(), DoubleEq(0.044336860885435536));
  EXPECT_THAT(actual[3].convertToDouble(),
              DoubleNear(0.044336860885435536, 1e-14));
}

TEST(ChebyshevTest, ExpAutoSelectDegree) {
  auto func = [](const APFloat& x) {
    return APFloat(std::exp(x.convertToDouble()));
  };
  SmallVector<APFloat> coeffs;
  interpolateChebyshevWithSmartDegreeSelection(func, coeffs);
  polynomial::ChebyshevPolynomial chebPoly =
      polynomial::ChebyshevPolynomial(coeffs);
  FloatPolynomial result = chebPoly.toStandardBasis();

  // approximate infinity norm error on [-1, 1]
  double error = 0.0;
  int N = 100;
  for (int i = 0; i < N; ++i) {
    double input = 2.0 * i / (double)N - 1.0;
    double expected = std::exp(input);
    double actual = 0;
    for (auto& term : result.getTerms()) {
      actual += term.getCoefficient().convertToDouble() *
                std::pow(input, term.getExponent().getZExtValue());
    }
    error = std::max(error, std::abs(expected - actual));
  }
  EXPECT_LT(error, 1e-14);
}

// Evaluates a Chebyshev series on [-1, 1] with the Clenshaw recurrence.
static double evalChebyshev(const polynomial::ChebyshevPolynomial& poly,
                            double t) {
  double b1 = 0.0, b2 = 0.0;
  auto terms = poly.getTerms();
  for (size_t i = terms.size(); i-- > 1;) {
    double b0 = 2 * t * b1 - b2 + terms[i].convertToDouble();
    b2 = b1;
    b1 = b0;
  }
  return t * b1 - b2 + terms[0].convertToDouble();
}

TEST(ChebyshevTest, InterpolationMapsTheDomain) {
  // The interpolant of x on [-1, 3] is 1 + 2 * T_1 in the rescaled argument.
  auto identity = [](const APFloat& x) { return x; };
  polynomial::ChebyshevPolynomial poly =
      chebyshevInterpolation(identity, 1, -1.0, 3.0);
  ASSERT_EQ(poly.getTerms().size(), 2u);
  EXPECT_THAT(poly.getTerms()[0].convertToDouble(), DoubleNear(1.0, 1e-14));
  EXPECT_THAT(poly.getTerms()[1].convertToDouble(), DoubleNear(2.0, 1e-14));
}

TEST(ChebyshevTest, InterpolationOfSignIsAccurateAwayFromTheJump) {
  auto sign = [](const APFloat& x) {
    return APFloat(x.isNegative() ? -1.0 : (x.isZero() ? 0.0 : 1.0));
  };
  polynomial::ChebyshevPolynomial poly =
      chebyshevInterpolation(sign, 63, -200.0, 200.0);
  ASSERT_EQ(poly.getTerms().size(), 64u);
  // An odd function: the polynomial is zero at the jump.
  EXPECT_THAT(evalChebyshev(poly, 0.0), DoubleNear(0.0, 1e-12));
  double error = 0.0;
  for (int i = 0; i <= 1000; ++i) {
    double t = 0.5 + 0.5 * i / 1000.0;
    error = std::max(error, std::abs(evalChebyshev(poly, t) - 1.0));
    error = std::max(error, std::abs(evalChebyshev(poly, -t) + 1.0));
  }
  // The error decays with the distance from the jump; on the outer half of the
  // domain it stays below 0.05.
  EXPECT_LT(error, 0.05);
}

TEST(ChebyshevTest, ApproximationErrorOfInterpolant) {
  auto tanh = [](const APFloat& x) {
    return APFloat(std::tanh(x.convertToDouble()));
  };
  // A degree-5 polynomial cannot follow tanh on a wide interval.
  auto wide = chebyshevInterpolation(tanh, 5, -16.0, 16.0);
  EXPECT_GT(approximationError(tanh, wide, -16.0, 16.0), 0.3);
  auto narrow = chebyshevInterpolation(tanh, 15, -1.0, 1.0);
  EXPECT_LT(approximationError(tanh, narrow, -1.0, 1.0), 1e-6);
}

TEST(ChebyshevTest, ApproximationErrorIsAbsolute) {
  auto exp = [](const APFloat& x) {
    return APFloat(std::exp(x.convertToDouble()));
  };
  // exp reaches 686 on this interval. The error is not divided by that.
  auto low = chebyshevInterpolation(exp, 10, -10.13, 6.53);
  EXPECT_GT(approximationError(exp, low, -10.13, 6.53), 0.1);
  InterpolantWithError result =
      chebyshevInterpolationWithinError(exp, 1e-3, 511, -10.13, 6.53);
  EXPECT_LE(result.error, 1e-3);
  EXPECT_GT(result.interpolant.getTerms().size(), 13u);
}

TEST(ChebyshevTest, InterpolationWithinErrorFindsSmallDegree) {
  auto tanh = [](const APFloat& x) {
    return APFloat(std::tanh(x.convertToDouble()));
  };
  InterpolantWithError result =
      chebyshevInterpolationWithinError(tanh, 1e-3, 511, -16.0, 16.0);
  EXPECT_LE(result.error, 1e-3);
  int64_t degree = result.interpolant.getTerms().size() - 1;
  EXPECT_GT(degree, 40);
  EXPECT_LT(degree, 120);
  // One degree less misses the error.
  auto lower = chebyshevInterpolation(tanh, degree - 1, -16.0, 16.0);
  EXPECT_GT(approximationError(tanh, lower, -16.0, 16.0), 1e-3);
}

TEST(ChebyshevTest, InterpolationWithinErrorReportsUnreachableError) {
  auto step = [](const APFloat& x) {
    return APFloat(x.isNegative() ? 0.0 : 1.0);
  };
  InterpolantWithError result =
      chebyshevInterpolationWithinError(step, 1e-3, 63, -1.0, 1.0);
  EXPECT_GT(result.error, 1e-3);
  EXPECT_EQ(result.interpolant.getTerms().size(), 64u);
}

}  // namespace
}  // namespace approximation
}  // namespace heir
}  // namespace mlir
