// RUN: heir-opt --mlir-print-local-scope --canonicalize --secret-to-ckks %s | FileCheck %s

// A cast between float widths has nothing to do on a ciphertext: the value it
// encrypts is an approximate real number either way.

!f32 = !secret.secret<tensor<1024xf32>>
!f64 = !secret.secret<tensor<1024xf64>>

#mgmt = #mgmt.mgmt<level = 0, dimension = 2>

module attributes {ckks.schemeParam = #ckks.scheme_param<logN = 14, Q = [36028797019389953, 35184372121601, 35184372744193, 35184373006337, 35184373989377, 35184374874113], P = [36028797019488257, 36028797020209153], logDefaultScale = 45>} {
  // CHECK: func @extend_and_truncate
  // CHECK-SAME: ([[X:%[^:]*]]: [[CT:[^{]*]]
  // CHECK-NOT: arith.extf
  // CHECK-NOT: arith.truncf
  // CHECK: [[SUM:%.*]] = ckks.add [[X]], [[X]]
  // CHECK-NOT: arith.extf
  // CHECK-NOT: arith.truncf
  // CHECK: return [[SUM]]
  func.func @extend_and_truncate(%x : !f32 {mgmt.mgmt = #mgmt}) -> (!f32 {mgmt.mgmt = #mgmt}) {
    %0 = secret.generic(%x: !f32) {
      ^bb0(%X : tensor<1024xf32>):
        %1 = arith.extf %X : tensor<1024xf32> to tensor<1024xf64>
        secret.yield %1 : tensor<1024xf64>
    } -> (!f64 {mgmt.mgmt = #mgmt})
    %1 = secret.generic(%0: !f64, %0: !f64) {
      ^bb0(%A : tensor<1024xf64>, %B : tensor<1024xf64>):
        %2 = arith.addf %A, %B : tensor<1024xf64>
        secret.yield %2 : tensor<1024xf64>
    } -> (!f64 {mgmt.mgmt = #mgmt})
    %2 = secret.generic(%1: !f64) {
      ^bb0(%A : tensor<1024xf64>):
        %3 = arith.truncf %A : tensor<1024xf64> to tensor<1024xf32>
        secret.yield %3 : tensor<1024xf32>
    } -> (!f32 {mgmt.mgmt = #mgmt})
    return %2 : !f32
  }
}
