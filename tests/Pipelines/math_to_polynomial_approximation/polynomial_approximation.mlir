// RUN: heir-opt --math-to-polynomial-approximation %s | FileCheck %s --dump-input=always

// A ReLU is approximated with the composite-sign method by default: three
// chained polynomials compute step(x), and the result is x * step(x). The
// polynomials are lowered to arithmetic, and the last multiplication reads
// the input again.

// CHECK: @test_maximumf
func.func @test_maximumf(%x: tensor<10xf32> {secret.secret}) -> tensor<10xf32> {
  // CHECK-NOT: arith.maximumf
  // CHECK-NOT: polynomial.eval
  // CHECK: arith.mulf
  // CHECK: arith.addf
  // CHECK: return
  %c0 = arith.constant dense<0.0> : tensor<10xf32>
  %0 = arith.maximumf %x, %c0 : tensor<10xf32>
  return %0 : tensor<10xf32>
}
