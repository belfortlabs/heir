// RUN: heir-opt --annotate-mgmt --generate-param-ckks=min-slot-count=1024 --lower-levels-after-bootstrap %s | FileCheck %s

// The built-in Cyclops chain has 15 levels and prepares a rotation key per
// level. The first linear transform is followed by two multiplications, so
// its segment can drop by 11 levels and the transform runs at level 3. The
// second one ends the program and could drop by 13 to level 1, which would
// need a second set of rotation keys for the same diagonals. It stays at
// level 3 and shares the keys of the first.

// CHECK: func.func @main
// CHECK: mgmt.level_reduce %{{.*}} <levelToDrop = 11> {mgmt.mgmt = #mgmt.mgmt<level = 3>}
// CHECK: kernel.linear_transform
// CHECK: mgmt.bootstrap
// CHECK-SAME: level = 14
// CHECK: mgmt.level_reduce %{{.*}} <levelToDrop = 11> {mgmt.mgmt = #mgmt.mgmt<level = 3>}
// CHECK: kernel.linear_transform

module attributes {backend.cheddar, scheme.ckks} {
  func.func @main(%arg0: !secret.secret<tensor<8xf32>>) -> !secret.secret<tensor<8xf32>> {
    %diagonals = arith.constant dense<1.0> : tensor<2x8xf32>
    %r = secret.generic(%arg0: !secret.secret<tensor<8xf32>>) {
    ^body(%x: tensor<8xf32>):
      %t = kernel.linear_transform %x, %diagonals <diagonal_indices = [0, 1]> : tensor<8xf32>, tensor<2x8xf32> -> tensor<8xf32>
      %a = arith.mulf %t, %t : tensor<8xf32>
      %a1 = mgmt.relinearize %a : tensor<8xf32>
      %a2 = mgmt.modreduce %a1 : tensor<8xf32>
      %c = arith.mulf %a2, %a2 : tensor<8xf32>
      %c1 = mgmt.relinearize %c : tensor<8xf32>
      %c2 = mgmt.modreduce %c1 : tensor<8xf32>
      %b = mgmt.bootstrap %c2 : tensor<8xf32>
      %u = kernel.linear_transform %b, %diagonals <diagonal_indices = [0, 1]> : tensor<8xf32>, tensor<2x8xf32> -> tensor<8xf32>
      secret.yield %u : tensor<8xf32>
    } -> !secret.secret<tensor<8xf32>>
    return %r : !secret.secret<tensor<8xf32>>
  }
}
