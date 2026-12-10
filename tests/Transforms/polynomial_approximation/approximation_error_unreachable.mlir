// RUN: not heir-opt --polynomial-approximation=approximation-error=1e-6 %s 2>&1 | FileCheck %s

// The square root has a singularity at 0, so the error of its interpolant
// decreases slowly with the degree and no allowed degree meets a small error.
// CHECK: 'math.sqrt' op has no polynomial approximation of degree up to 511 on [0
func.func @unreachable(%x: f32 {secret.secret}) -> f32 {
  %0 = math.sqrt %x {domain_lower = 0.0, domain_upper = 2.0} : f32
  return %0 : f32
}
