// RUN: heir-opt --decompose-min-max-reductions %s | FileCheck %s

// CHECK: func.func @minimum
// CHECK-SAME: (%[[x:.*]]: tensor<4x3xf32>)
// CHECK-DAG: %[[zeros:.*]] = arith.constant dense<0.000000e+00> : tensor<4xf32>
// CHECK-DAG: %[[s0:.*]] = tensor.extract_slice %[[x]][0, 0] [4, 1] [1, 1] : tensor<4x3xf32> to tensor<4xf32>
// CHECK-DAG: %[[s1:.*]] = tensor.extract_slice %[[x]][0, 1] [4, 1] [1, 1] : tensor<4x3xf32> to tensor<4xf32>
// CHECK-DAG: %[[s2:.*]] = tensor.extract_slice %[[x]][0, 2] [4, 1] [1, 1] : tensor<4x3xf32> to tensor<4xf32>
// CHECK: %[[d01:.*]] = arith.subf %[[s0]], %[[s1]]
// CHECK: %[[r01:.*]] = arith.maximumf %[[d01]], %[[zeros]] {degree = 31 : i32, domain_lower = -3.000000e+00 : f64, domain_upper = 3.000000e+00 : f64}
// CHECK: %[[m01:.*]] = arith.subf %[[s0]], %[[r01]]
// CHECK: %[[d:.*]] = arith.subf %[[m01]], %[[s2]]
// CHECK: %[[r:.*]] = arith.maximumf %[[d]], %[[zeros]] {degree = 31 : i32, domain_lower = -3.000000e+00 : f64, domain_upper = 3.000000e+00 : f64}
// CHECK: %[[m:.*]] = arith.subf %[[m01]], %[[r]]
// CHECK-NOT: linalg.reduce
// CHECK: return %[[m]]
func.func @minimum(%x: tensor<4x3xf32>) -> tensor<4xf32> {
  %inf = arith.constant dense<0x7F800000> : tensor<4xf32>
  %0 = linalg.reduce ins(%x : tensor<4x3xf32>) outs(%inf : tensor<4xf32>) dimensions = [1] {degree = 31 : i32, domain_lower = -1.0, domain_upper = 2.0}
    (%in: f32, %init: f32) {
      %1 = arith.minimumf %in, %init : f32
      linalg.yield %1 : f32
    }
  return %0 : tensor<4xf32>
}
