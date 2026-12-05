// An op that the pass rejects must fail the tool: before, the error was
// printed, the exact math.exp stayed in the output and heir-opt exited with 0.
// RUN: not heir-opt --polynomial-approximation %s 2>&1 | FileCheck %s

// CHECK: error: polynomial approximation produced a coefficient
// CHECK-SAME: overflows the element type 'f32'
func.func @coefficient_overflow_exp(%x: tensor<4xf32> {secret.secret}) -> tensor<4xf32> {
  %0 = math.exp %x {domain_lower = -865.418 : f64, domain_upper = 285.9055 : f64} : tensor<4xf32>
  return %0 : tensor<4xf32>
}
