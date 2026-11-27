// RUN: heir-opt --outline-function-chunks=max-ops=2 %s | FileCheck %s

// CHECK: func.func private @f__chunk0(%[[a:.*]]: i32, %[[b:.*]]: i32) -> (i32, i32)
// CHECK:   %[[s:.*]] = arith.addi %[[a]], %[[b]]
// CHECK:   %[[t:.*]] = arith.muli %[[s]], %[[a]]
// CHECK:   return %[[s]], %[[t]]

// CHECK: func.func private @f__chunk1(%[[s1:.*]]: i32, %[[t1:.*]]: i32) -> i32
// CHECK:   %[[u:.*]] = arith.addi %[[s1]], %[[t1]]
// CHECK:   %[[v:.*]] = arith.muli %[[u]], %[[u]]
// CHECK:   return %[[v]]

// CHECK: func.func private @f__chunk2(%[[v2:.*]]: i32, %[[b2:.*]]: i32) -> i32
// CHECK:   %[[w:.*]] = arith.addi %[[v2]], %[[b2]]
// CHECK:   return %[[w]]

// CHECK: func.func @f(%[[x:.*]]: i32, %[[y:.*]]: i32) -> i32
// CHECK:   %[[c0:.*]]:2 = call @f__chunk0(%[[x]], %[[y]])
// CHECK:   %[[c1:.*]] = call @f__chunk1(%[[c0]]#0, %[[c0]]#1)
// CHECK:   %[[c2:.*]] = call @f__chunk2(%[[c1]], %[[y]])
// CHECK:   return %[[c2]]
func.func @f(%a: i32, %b: i32) -> i32 {
  %s = arith.addi %a, %b : i32
  %t = arith.muli %s, %a : i32
  %u = arith.addi %s, %t : i32
  %v = arith.muli %u, %u : i32
  %w = arith.addi %v, %b : i32
  return %w : i32
}

// A value defined in a region stays local to its operation, and a value used
// only inside a region is still an input of the chunk.
// CHECK: func.func private @g__chunk0(%[[n:.*]]: i32) -> i32
// CHECK:   affine.for
// CHECK:     arith.addi %{{.*}}, %[[n]]
// CHECK: func.func private @g__chunk1
// CHECK: func.func @g
func.func @g(%n: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %sum = affine.for %i = 0 to 4 iter_args(%acc = %zero) -> (i32) {
    %next = arith.addi %acc, %n : i32
    affine.yield %next : i32
  }
  %r = arith.addi %sum, %sum : i32
  return %r : i32
}

// CHECK: func.func @small
// CHECK-NOT: call
func.func @small(%a: i32) -> i32 {
  %s = arith.addi %a, %a : i32
  return %s : i32
}
