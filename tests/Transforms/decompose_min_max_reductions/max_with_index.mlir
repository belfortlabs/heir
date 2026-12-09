// RUN: heir-opt --decompose-min-max-reductions --split-input-file %s | FileCheck %s

// torch's max(dim), with the index of the maximum not used.

// CHECK: func.func @max_dim
// CHECK-SAME: (%[[x:.*]]: tensor<2x2xf32>)
// CHECK-DAG: %[[s0:.*]] = tensor.extract_slice %[[x]][0, 0] [2, 1] [1, 1] : tensor<2x2xf32> to tensor<2xf32>
// CHECK-DAG: %[[s1:.*]] = tensor.extract_slice %[[x]][0, 1] [2, 1] [1, 1] : tensor<2x2xf32> to tensor<2xf32>
// CHECK: %[[d:.*]] = arith.subf %[[s0]], %[[s1]]
// CHECK: %[[r:.*]] = arith.maximumf %[[d]]
// CHECK: %[[m:.*]] = arith.addf %[[s1]], %[[r]]
// CHECK-NOT: linalg.generic
// CHECK: return %[[m]]
func.func @max_dim(%x: tensor<2x2xf32>) -> tensor<2xf32> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %c0 = arith.constant 0 : i64
  %e0 = tensor.empty() : tensor<2xf32>
  %e1 = tensor.empty() : tensor<2xi64>
  %init = linalg.fill ins(%neg_inf : f32) outs(%e0 : tensor<2xf32>) -> tensor<2xf32>
  %idx = linalg.fill ins(%c0 : i64) outs(%e1 : tensor<2xi64>) -> tensor<2xi64>
  %0:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<2x2xf32>) outs(%init, %idx : tensor<2xf32>, tensor<2xi64>) {
  ^bb0(%in: f32, %out: f32, %out_idx: i64):
    %i = linalg.index 1 : index
    %i64 = arith.index_cast %i : index to i64
    %max = arith.maximumf %in, %out : f32
    %gt = arith.cmpf ogt, %in, %out : f32
    %sel = arith.select %gt, %i64, %out_idx : i64
    linalg.yield %max, %sel : f32, i64
  } -> (tensor<2xf32>, tensor<2xi64>)
  return %0#0 : tensor<2xf32>
}

// -----

// The index is used, so the reduction stays.

// CHECK: func.func @arg_max
// CHECK: linalg.generic
func.func @arg_max(%x: tensor<2x2xf32>) -> tensor<2xi64> {
  %neg_inf = arith.constant 0xFF800000 : f32
  %c0 = arith.constant 0 : i64
  %e0 = tensor.empty() : tensor<2xf32>
  %e1 = tensor.empty() : tensor<2xi64>
  %init = linalg.fill ins(%neg_inf : f32) outs(%e0 : tensor<2xf32>) -> tensor<2xf32>
  %idx = linalg.fill ins(%c0 : i64) outs(%e1 : tensor<2xi64>) -> tensor<2xi64>
  %0:2 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0)>], iterator_types = ["parallel", "reduction"]} ins(%x : tensor<2x2xf32>) outs(%init, %idx : tensor<2xf32>, tensor<2xi64>) {
  ^bb0(%in: f32, %out: f32, %out_idx: i64):
    %i = linalg.index 1 : index
    %i64 = arith.index_cast %i : index to i64
    %max = arith.maximumf %in, %out : f32
    %gt = arith.cmpf ogt, %in, %out : f32
    %sel = arith.select %gt, %i64, %out_idx : i64
    linalg.yield %max, %sel : f32, i64
  } -> (tensor<2xf32>, tensor<2xi64>)
  return %0#1 : tensor<2xi64>
}
