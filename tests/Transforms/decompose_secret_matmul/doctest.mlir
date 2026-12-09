// RUN: heir-opt --decompose-secret-matmul --mlir-print-local-scope %s | FileCheck %s

// CHECK: func.func @secret_matmul
// CHECK-SAME: (%[[a:.*]]: tensor<2x3xf32> {secret.secret}, %[[b:.*]]: tensor<3x4xf32> {secret.secret})
// CHECK: %[[lhs:.*]] = linalg.generic
// CHECK-SAME: affine_map<(d0, d1, d2) -> (d0, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-SAME: ins(%[[a]] : tensor<2x3xf32>) outs(%{{.*}} : tensor<2x4x3xf32>)
// CHECK: %[[rhs:.*]] = linalg.generic
// CHECK-SAME: affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>
// CHECK-SAME: ins(%[[b]] : tensor<3x4xf32>) outs(%{{.*}} : tensor<2x4x3xf32>)
// CHECK: %[[product:.*]] = arith.mulf %[[lhs]], %[[rhs]] : tensor<2x4x3xf32>
// CHECK: %[[sum:.*]] = linalg.generic
// CHECK-SAME: affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1)>
// CHECK-SAME: iterator_types = ["parallel", "parallel", "reduction"]
// CHECK-SAME: ins(%[[product]] : tensor<2x4x3xf32>) outs(%{{.*}} : tensor<2x4xf32>)
// CHECK: arith.addf
// CHECK-NOT: linalg.matmul
// CHECK: return %[[sum]]
func.func @secret_matmul(%a: tensor<2x3xf32> {secret.secret}, %b: tensor<3x4xf32> {secret.secret}) -> tensor<2x4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4xf32>) -> tensor<2x4xf32>
  %0 = linalg.matmul ins(%a, %b : tensor<2x3xf32>, tensor<3x4xf32>) outs(%init : tensor<2x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// A product with a cleartext matrix is linear in its secret input and stays.

// CHECK: func.func @cleartext_matmul
// CHECK: linalg.matmul
// CHECK-NOT: arith.mulf
func.func @cleartext_matmul(%a: tensor<2x3xf32> {secret.secret}, %b: tensor<3x4xf32>) -> tensor<2x4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<2x4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<2x4xf32>) -> tensor<2x4xf32>
  %0 = linalg.matmul ins(%a, %b : tensor<2x3xf32>, tensor<3x4xf32>) outs(%init : tensor<2x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// CHECK: func.func @secret_batch_matmul
// CHECK: linalg.generic
// CHECK-SAME: ins(%{{.*}} : tensor<5x2x3xf32>) outs(%{{.*}} : tensor<5x2x4x3xf32>)
// CHECK: linalg.generic
// CHECK-SAME: ins(%{{.*}} : tensor<5x3x4xf32>) outs(%{{.*}} : tensor<5x2x4x3xf32>)
// CHECK: arith.mulf
// CHECK: linalg.generic
// CHECK-NOT: linalg.batch_matmul
func.func @secret_batch_matmul(%a: tensor<5x2x3xf32> {secret.secret}, %b: tensor<5x3x4xf32> {secret.secret}) -> tensor<5x2x4xf32> {
  %zero = arith.constant 0.0 : f32
  %empty = tensor.empty() : tensor<5x2x4xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<5x2x4xf32>) -> tensor<5x2x4xf32>
  %0 = linalg.batch_matmul ins(%a, %b : tensor<5x2x3xf32>, tensor<5x3x4xf32>) outs(%init : tensor<5x2x4xf32>) -> tensor<5x2x4xf32>
  return %0 : tensor<5x2x4xf32>
}
