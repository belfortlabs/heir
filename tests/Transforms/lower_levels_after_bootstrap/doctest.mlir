// RUN: heir-opt --annotate-mgmt --lower-levels-after-bootstrap %s | FileCheck %s

// The chain has six levels. The argument is used for one multiplication
// before the first bootstrap, and the bootstrapped value for two, so both
// start higher than they need to: the argument drops from level 5 to level
// 1, and the bootstrap's result from level 5 to level 2.

// CHECK: func.func @main
// CHECK-SAME: {mgmt.mgmt = #mgmt.mgmt<level = 5>}
// CHECK: mgmt.level_reduce %{{.*}} <levelToDrop = 4> {mgmt.mgmt = #mgmt.mgmt<level = 1>}
// CHECK: arith.mulf
// CHECK-SAME: level = 1
// CHECK: mgmt.modreduce
// CHECK-SAME: level = 0
// CHECK: mgmt.bootstrap
// CHECK-SAME: level = 5
// CHECK: mgmt.level_reduce %{{.*}} <levelToDrop = 3> {mgmt.mgmt = #mgmt.mgmt<level = 2>}
// CHECK: arith.mulf
// CHECK-SAME: level = 2
// CHECK: mgmt.modreduce
// CHECK-SAME: level = 1
// CHECK: arith.mulf
// CHECK-SAME: level = 1
// CHECK: mgmt.modreduce
// CHECK-SAME: level = 0
module attributes {backend.lattigo, scheme.ckks, mgmt.top_level = 5 : i64} {
  func.func @main(%arg0: !secret.secret<tensor<8xf32>>) -> !secret.secret<tensor<8xf32>> {
    %r = secret.generic(%arg0: !secret.secret<tensor<8xf32>>) {
    ^body(%x: tensor<8xf32>):
      %a = arith.mulf %x, %x : tensor<8xf32>
      %a1 = mgmt.relinearize %a : tensor<8xf32>
      %a2 = mgmt.modreduce %a1 : tensor<8xf32>
      %b = mgmt.bootstrap %a2 : tensor<8xf32>
      %c = arith.mulf %b, %b : tensor<8xf32>
      %c1 = mgmt.relinearize %c : tensor<8xf32>
      %c2 = mgmt.modreduce %c1 : tensor<8xf32>
      %d = arith.mulf %c2, %c2 : tensor<8xf32>
      %d1 = mgmt.relinearize %d : tensor<8xf32>
      %d2 = mgmt.modreduce %d1 : tensor<8xf32>
      secret.yield %d2 : tensor<8xf32>
    } -> !secret.secret<tensor<8xf32>>
    return %r : !secret.secret<tensor<8xf32>>
  }
}
