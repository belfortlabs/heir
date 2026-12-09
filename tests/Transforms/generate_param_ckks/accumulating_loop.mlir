// RUN: heir-opt --generate-param-ckks=first-mod-bits=0 %s | FileCheck %s

// The loop adds to an element of its tensor in every iteration, so the bound
// of the tensor grows with every visit of the loop body. The range analysis
// gives up on it instead of following it, and the parameters come from the
// secret value, whose range is 1: 45 + ceil(log2(1)) + 2 = 47 bits, a prime
// of 15 digits.

// CHECK: {ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = {{\[[0-9]{15}\]}}, P = [{{[0-9]+}}], logDefaultScale = 45>
module {
  func.func @accumulate(%arg0: tensor<8xf32>) -> tensor<8xf32> {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %step = arith.constant 3.0 : f32
    %0 = scf.for %i = %c0 to %c8 step %c1 iter_args(%acc = %arg0) -> (tensor<8xf32>) {
      %1 = tensor.extract %acc[%c0] : tensor<8xf32>
      %2 = arith.addf %1, %step : f32
      %3 = tensor.insert %2 into %acc[%c0] : tensor<8xf32>
      scf.yield %3 : tensor<8xf32>
    }
    return %0 : tensor<8xf32>
  }
  func.func @main(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) {
    %1 = secret.generic(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 0>}} {
    ^body(%input0: f32):
      %2 = arith.addf %input0, %input0 {mgmt.mgmt = #mgmt.mgmt<level = 0>} : f32
      secret.yield %2 : f32
    } -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 0>})
    return %1 : !secret.secret<f32>
  }
}
