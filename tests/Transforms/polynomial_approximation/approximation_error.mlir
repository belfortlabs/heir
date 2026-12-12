// RUN: heir-opt --polynomial-approximation=approximation-error=1e-3 %s | FileCheck %s

// A wide domain needs a higher degree than the default of 5: the polynomial
// has more than 40 coefficients.
// CHECK: @wide
// CHECK-NOT: math.tanh
// CHECK: polynomial.eval
// CHECK-SAME: <[{{([^],]+, ){40,}[^],]+}}]>
func.func @wide(%x: f32 {secret.secret}) -> f32 {
  %0 = math.tanh %x {domain_lower = -16.0, domain_upper = 16.0} : f32
  return %0 : f32
}

// On a narrow domain a low degree is enough.
// CHECK: @narrow
// CHECK: polynomial.eval
// CHECK-SAME: <[{{([^],]+, ){1,8}[^],]+}}]>
// CHECK: return
func.func @narrow(%x: f32 {secret.secret}) -> f32 {
  %0 = math.tanh %x {domain_lower = -0.5, domain_upper = 0.5} : f32
  return %0 : f32
}

// A `degree` attribute takes precedence.
// CHECK: @fixed
// CHECK: polynomial.eval
// CHECK-SAME: <[{{([^],]+, ){3}[^],]+}}]>
// CHECK: return
func.func @fixed(%x: f32 {secret.secret}) -> f32 {
  %0 = math.tanh %x {degree = 3 : i32, domain_lower = -16.0, domain_upper = 16.0} : f32
  return %0 : f32
}

// The error is absolute. exp reaches 686 on this domain, so an error of 1e-3
// relative to that would be 0.7 on a result that may be 0.02, and 11
// coefficients would do; an absolute 1e-3 takes more.
// CHECK: @large_values
// CHECK: polynomial.eval
// CHECK-SAME: <[{{([^],]+, ){13,}[^],]+}}]>
// CHECK: return
func.func @large_values(%x: f32 {secret.secret}) -> f32 {
  %0 = math.exp %x {domain_lower = -10.13, domain_upper = 6.53} : f32
  return %0 : f32
}
