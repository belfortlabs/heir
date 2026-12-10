// RUN: not heir-opt --polynomial-approximation=require-domain=true --split-input-file %s 2>&1 | FileCheck %s

// With require-domain, an approximated op needs both domain attributes.

// CHECK: 'math.tanh' op is approximated by a polynomial, which needs the range of its secret operand: set `domain_lower` and `domain_upper`
func.func @no_domain(%x: f32 {secret.secret}) -> f32 {
  %0 = math.tanh %x : f32
  return %0 : f32
}

// -----

// CHECK: 'math_ext.sign' op is approximated by a polynomial
func.func @only_lower(%x: f32 {secret.secret}) -> f32 {
  %0 = math_ext.sign %x {domain_lower = -4.0} : f32
  return %0 : f32
}

// -----

// CHECK: 'arith.maximumf' op is approximated by a polynomial
func.func @relu(%x: f32 {secret.secret}) -> f32 {
  %zero = arith.constant 0.0 : f32
  %0 = arith.maximumf %x, %zero : f32
  return %0 : f32
}
