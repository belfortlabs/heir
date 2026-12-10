#ifndef LIB_UTILS_APPROXIMATION_CHEBYSHEV_H_
#define LIB_UTILS_APPROXIMATION_CHEBYSHEV_H_

#include <cstdint>
#include <functional>

#include "lib/Utils/Polynomial/Polynomial.h"
#include "llvm/include/llvm/ADT/APFloat.h"   // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace approximation {

/// Generate Chebyshev points of the second kind, storing them in the results
/// outparameter. The output points are ordered left to right on the interval
/// [-1, 1].
///
/// This is a port of the chebfun routine at
/// https://github.com/chebfun/chebfun/blob/db207bc9f48278ca4def15bf90591bfa44d0801d/%40chebtech2/chebpts.m#L34
void getChebyshevPoints(int64_t numPoints,
                        ::llvm::SmallVector<::llvm::APFloat>& results);

/// Convert a vector of Chebyshev coefficients to the monomial basis. If the
/// Chebyshev polynomials are T_0, T_1, ..., then entry i of the input vector
/// is the coefficient of T_i.
polynomial::FloatPolynomial chebyshevToMonomial(
    const ::llvm::SmallVector<::llvm::APFloat>& coefficients);

/// Interpolate Chebyshev coefficients for a given set of points. The values in
/// chebEvalPoints are assumed to be evaluations of the target function on the
/// first N+1 Chebyshev points of the second kind, where N is the degree of the
/// interpolating polynomial. The produced coefficients are stored in the
/// outparameter outputChebCoeffs.
///
/// A port of chebfun vals2coeffs, cf.
/// https://github.com/chebfun/chebfun/blob/69c12cf75f93cb2f36fd4cfd5e287662cd2f1091/%40ballfun/vals2coeffs.m
/// based on the a trigonometric interpolation via the FFT.
///
/// Cf. Henrici, "Fast Fourier Methods in Computational Complex Analysis"
/// https://doi.org/10.1137/1021093
/// https://people.math.ethz.ch/~hiptmair/Seminars/CONVQUAD/Articles/HEN79.pdf
void interpolateChebyshev(
    ::llvm::ArrayRef<::llvm::APFloat> chebEvalPoints,
    ::llvm::SmallVector<::llvm::APFloat>& outputChebCoeffs);

/// Computes a Chebyshev interpolant of the given function on the unit interval,
/// automatically choosing the degree of the approximation to ensure that (a)
/// the degree is not more than maxDegree, or (b) the absolute error is less
/// than the given tolerance.
void interpolateChebyshevWithSmartDegreeSelection(
    const std::function<APFloat(APFloat)>& func,
    ::llvm::SmallVector<::llvm::APFloat>& outputChebCoeffs,
    double tolerance = 1e-16, int64_t maxDegree = 129);

/// Computes the Chebyshev interpolant of degree `degree` of the given function
/// on the interval [lower, upper]: the polynomial that agrees with the
/// function at the degree + 1 Chebyshev points of the second kind. The result
/// is in the Chebyshev basis on [-1, 1]; its argument still needs to be
/// rescaled from [lower, upper] to that interval.
///
/// For a function with a jump the interpolant is the better choice over a
/// near-minimax approximation: no polynomial has a maximum error below half
/// the jump, so minimising the maximum error does not constrain the polynomial
/// away from the jump, whereas the error of the interpolant decays with the
/// distance from it.
polynomial::ChebyshevPolynomial chebyshevInterpolation(
    const std::function<::llvm::APFloat(::llvm::APFloat)>& func, int64_t degree,
    double lower = -1.0, double upper = 1.0);

/// The largest error of `approximant` as an approximation of the given
/// function on [lower, upper], relative to the larger of 1 and the largest
/// absolute value of the function there. The polynomial is in the Chebyshev
/// basis on [-1, 1], as chebyshevInterpolation returns it. The error is
/// measured on a grid much finer than the degree of the polynomial resolves.
double approximationError(
    const std::function<::llvm::APFloat(::llvm::APFloat)>& func,
    const polynomial::ChebyshevPolynomial& approximant, double lower = -1.0,
    double upper = 1.0);

/// A Chebyshev interpolant together with its approximationError.
struct InterpolantWithError {
  polynomial::ChebyshevPolynomial interpolant;
  double error;
};

/// Searches for a Chebyshev interpolant of the given function on
/// [lower, upper] of low degree whose approximationError is at most
/// `maxError`. The search doubles the degree until the error is met and then
/// bisects, so the result has the smallest such degree when the error
/// decreases with the degree. When no degree up to `maxDegree` meets the
/// error, the result is the interpolant of degree `maxDegree` and its error
/// is above `maxError`.
InterpolantWithError chebyshevInterpolationWithinError(
    const std::function<::llvm::APFloat(::llvm::APFloat)>& func,
    double maxError, int64_t maxDegree, double lower = -1.0,
    double upper = 1.0);

}  // namespace approximation
}  // namespace heir
}  // namespace mlir

#endif  // LIB_UTILS_APPROXIMATION_CHEBYSHEV_H_
