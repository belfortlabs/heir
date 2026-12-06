// RUN: heir-opt %s --lower-polynomial-eval='method=pscheb min-coefficient-threshold=1e-9' | FileCheck %s

// A ReLU approximated on a domain of negative values has only coefficients
// below the threshold. Its value is zero.

!poly_ty = !polynomial.polynomial<ring=<coefficientType=f64>>
#poly = #polynomial.typed_chebyshev_polynomial<[
      0.0, 1.0e-17, -3.0e-18, 0.0, 2.0e-17
]> : !poly_ty

// CHECK: @test_zero_polynomial
// CHECK-SAME: (%[[X:.+]]: f64)
// CHECK-NOT: polynomial.eval
// CHECK: %[[ZERO:.+]] = arith.constant 0.0
// CHECK: return %[[ZERO]]
func.func @test_zero_polynomial(%x: f64) -> f64 {
  %0 = polynomial.eval #poly, %x {domain_lower = -6.0 : f64, domain_upper = -2.0 : f64} : f64
  return %0 : f64
}
