// RUN: heir-opt --outline-function-chunks=max-ops=2 %s | FileCheck %s
// RUN: heir-opt --outline-function-chunks="max-ops=2 only-builtin-results=true" %s | FileCheck %s --check-prefix=BUILTIN
// RUN: heir-opt --outline-function-chunks="max-ops=2 hoist-allocations=true" %s | FileCheck %s --check-prefix=HOIST

// CHECK: func.func private @f__chunk0(%[[a:.*]]: i32, %[[b:.*]]: i32) -> (i32, i32)
// CHECK-SAME: no_inline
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

// A scalar constant is repeated in each chunk that uses it.
// CHECK: func.func private @h__chunk0(%[[a:.*]]: i32) -> i32
// CHECK:   %[[c:.*]] = arith.constant 7 : i32
// CHECK:   %[[s:.*]] = arith.addi %[[a]], %[[c]]
// CHECK:   return %[[s]]
// CHECK: func.func private @h__chunk1(%[[s1:.*]]: i32) -> i32
// CHECK:   %[[c1:.*]] = arith.constant 7 : i32
// CHECK:   %[[t:.*]] = arith.muli %[[s1]], %[[c1]]
// CHECK:   %[[u:.*]] = arith.addi %[[t]], %[[t]]
// CHECK:   return %[[u]]
// CHECK: func.func @h
func.func @h(%a: i32) -> i32 {
  %c = arith.constant 7 : i32
  %s = arith.addi %a, %c : i32
  %t = arith.muli %s, %c : i32
  %u = arith.addi %t, %t : i32
  return %u : i32
}

// A value of a dialect type crosses a chunk boundary unless the pass is told
// to keep it in one chunk with its users.
// CHECK: func.func private @d__chunk0({{.*}}) -> (index, !plaintext)
// CHECK: func.func private @d__chunk1
// CHECK: func.func @d
// BUILTIN: func.func private @d__chunk0({{.*}}) -> index
// BUILTIN:   memref.load
// BUILTIN:   memref.store
// BUILTIN: func.func private @d__chunk1(%{{.*}}: index) -> index
// BUILTIN: func.func @d
func.func @d(%a: memref<4x!cheddar.plaintext>, %b: memref<4x!cheddar.plaintext>, %i: index) -> index {
  %j = arith.addi %i, %i : index
  %p = memref.load %a[%j] : memref<4x!cheddar.plaintext>
  memref.store %p, %b[%j] : memref<4x!cheddar.plaintext>
  %k = arith.addi %j, %j : index
  return %k : index
}

// An argument of the function keeps its attributes in a chunk.
// CHECK: func.func private @k__chunk0(%{{.*}}: !{{.*}}context {cheddar.support = "context"},
// CHECK: func.func private @k__chunk1(%{{.*}}: !{{.*}}context {cheddar.support = "context"},
// CHECK: func.func @k
func.func @k(%ctx: !cheddar.context {cheddar.support = "context"}, %a: memref<!cheddar.ciphertext>, %b: memref<!cheddar.ciphertext>) {
  cheddar.neg %ctx, %a, %b : (!cheddar.context, memref<!cheddar.ciphertext>, memref<!cheddar.ciphertext>) -> ()
  cheddar.neg %ctx, %b, %a : (!cheddar.context, memref<!cheddar.ciphertext>, memref<!cheddar.ciphertext>) -> ()
  cheddar.neg %ctx, %a, %b : (!cheddar.context, memref<!cheddar.ciphertext>, memref<!cheddar.ciphertext>) -> ()
  return
}


// A view is repeated in the chunk that uses it, which takes the viewed buffer
// instead.
// CHECK: func.func private @s__chunk1(%[[m:.*]]: memref<4xf32>, %{{.*}}: f32) -> f32
// CHECK:   memref.subview %[[m]][1] [2] [1]
// CHECK:   memref.load
// CHECK: func.func @s
func.func @s(%m: memref<4xf32>, %v: f32) -> f32 {
  %sv = memref.subview %m[1] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1], offset: 1>>
  %c = arith.constant 0 : index
  %x = memref.load %sv[%c] : memref<2xf32, strided<[1], offset: 1>>
  %y = arith.addf %x, %v : f32
  return %y : f32
}

// A chunk returns a buffer it allocates for a later chunk, unless the pass is
// told to keep such an allocation in the function.
// CHECK: func.func private @p__chunk0(%{{.*}}: f32) -> memref<f32>
// CHECK: func.func @p
// HOIST: func.func private @p__chunk0(%{{.*}}: f32, %{{.*}}: memref<f32>) attributes
// HOIST:   memref.store
// HOIST: func.func private @p__chunk1(%{{.*}}: memref<f32>) -> f32
// HOIST: func.func @p
// HOIST:   %[[a:.*]] = memref.alloc() : memref<f32>
// HOIST:   call @p__chunk0(%{{.*}}, %[[a]])
// HOIST:   call @p__chunk1(%[[a]])
func.func @p(%v: f32) -> f32 {
  %a = memref.alloc() : memref<f32>
  memref.store %v, %a[] : memref<f32>
  %x = memref.load %a[] : memref<f32>
  %y = arith.addf %x, %x : f32
  return %y : f32
}
