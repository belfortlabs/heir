// RUN: heir-opt --polynomial-approximation=require-domain=true %s | FileCheck %s

// An op with both domain attributes is approximated as usual.
// CHECK: @with_domain
// CHECK-NOT: math.tanh
// CHECK: polynomial.eval
func.func @with_domain(%x: f32 {secret.secret}) -> f32 {
  %0 = math.tanh %x {domain_lower = -4.0, domain_upper = 4.0} : f32
  return %0 : f32
}

// A cleartext op is not approximated and needs no domain.
// CHECK: @cleartext
// CHECK: math.tanh
func.func @cleartext(%x: f32) -> f32 {
  %0 = math.tanh %x : f32
  return %0 : f32
}
