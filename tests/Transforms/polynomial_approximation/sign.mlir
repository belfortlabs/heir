// RUN: heir-opt --polynomial-approximation %s | FileCheck %s

// The sign has a jump, so its polynomial is the interpolant in the Chebyshev
// points rather than a near-minimax fit. The cubic through sign at -1, -1/2,
// 1/2 and 1 is 7/3 x - 4/3 x^3 = 4/3 T_1 - 1/3 T_3.

// CHECK: @test_sign
// CHECK-SAME: (%[[X:.*]]: f32 {secret.secret})
func.func @test_sign(%x: f32 {secret.secret}) -> f32 {
  // CHECK: %[[POLY:.*]] = polynomial.eval
  // CHECK-SAME: typed_chebyshev_polynomial <[{{[^,]*}}, 1.33333{{[0-9]*}}, {{[^,]*}}, -0.33333{{[0-9]*}}]>
  // CHECK-SAME: %[[X]]
  // CHECK-SAME: domain_lower = -4.000000e+00 : f64
  // CHECK-SAME: domain_upper = 4.000000e+00 : f64
  // CHECK: return %[[POLY]] : f32
  %0 = math_ext.sign %x {degree = 3 : i32, domain_lower = -4.0 : f64, domain_upper = 4.0 : f64} : f32
  return %0 : f32
}
