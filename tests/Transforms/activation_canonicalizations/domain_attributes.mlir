// RUN: heir-opt --activation-canonicalizations --canonicalize %s | FileCheck %s

// CHECK: func.func @relu_with_domain_attributes
// CHECK-SAME: (%[[ARG0:.*]]: f32) -> f32
// CHECK: %[[A:.*]] = arith.constant 0
// CHECK-NEXT: arith.maximumf %[[ARG0]], %[[A]] {domain_lower = -6.670000e+00 : f64, domain_upper = 6.550000e+00 : f64}
// CHECK: return
func.func @relu_with_domain_attributes(%arg0: f32) -> f32 {
  %cst_0 = arith.constant 0.000000e+00 : f32
  %0 = arith.cmpf ugt, %arg0, %cst_0 : f32
  %1 = arith.select %0, %arg0, %cst_0 {domain_lower = -6.67 : f64, domain_upper = 6.55 : f64} : f32
  return %1 : f32
}

// The exponential of a sigmoid reads -x, so the sigmoid's range is the
// negated range of the exponential.

// CHECK: func.func @sigmoid_with_domain_attributes
// CHECK-SAME: (%[[ARG0:.*]]: f32) -> f32
// CHECK: math_ext.sigmoid %[[ARG0]] {domain_lower = -3.000000e+00 : f64, domain_upper = 5.000000e+00 : f64}
// CHECK: return
func.func @sigmoid_with_domain_attributes(%arg0: f32) -> f32 {
  %one = arith.constant 1.0 : f32
  %neg = arith.negf %arg0 : f32
  %exp = math.exp %neg {domain_lower = -5.0 : f64, domain_upper = 3.0 : f64} : f32
  %sum = arith.addf %exp, %one : f32
  %result = arith.divf %one, %sum {domain_lower = 1.0 : f64, domain_upper = 21.0 : f64} : f32
  return %result : f32
}
