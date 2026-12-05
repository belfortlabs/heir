// RUN: not heir-opt --strided-layout-propagation=skip-unsupported=true --layout-propagation %s 2>&1 | FileCheck %s

// When strided-layout-propagation left the module unchanged, the errors of
// this pass name the operation that it stopped at.

// CHECK: error: 'linalg.matvec' op is only supported with strided layouts, and strided-layout-propagation did not apply to this module
// CHECK-NOT: run that pass on its own
// CHECK: note: strided-layout-propagation stopped at this operation: 'tensor_ext.rotate' op is not supported on secret tensors
func.func @matvec(%arg0: !secret.secret<tensor<16xf32>>, %m: tensor<16x16xf32>) -> !secret.secret<tensor<16xf32>> {
  %init = arith.constant dense<0.000000e+00> : tensor<16xf32>
  %shift = arith.constant 1 : index
  %0 = secret.generic(%arg0 : !secret.secret<tensor<16xf32>>) {
  ^body(%input0: tensor<16xf32>):
    %1 = linalg.matvec ins(%m, %input0 : tensor<16x16xf32>, tensor<16xf32>) outs(%init : tensor<16xf32>) -> tensor<16xf32>
    %2 = tensor_ext.rotate %1, %shift : tensor<16xf32>, index
    secret.yield %2 : tensor<16xf32>
  } -> !secret.secret<tensor<16xf32>>
  return %0 : !secret.secret<tensor<16xf32>>
}
