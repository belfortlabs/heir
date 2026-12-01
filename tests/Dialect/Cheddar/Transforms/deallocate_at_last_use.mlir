// RUN: heir-opt --cheddar-deallocate-at-last-use %s | FileCheck %s

// A deallocation moves up to the last use of its buffer.
// CHECK: func.func @last_use
// CHECK: %[[a:.*]] = memref.alloc() : memref<4xf32>
// CHECK: %[[b:.*]] = memref.alloc() : memref<4xf32>
// CHECK: memref.copy %[[in:.*]], %[[a]]
// CHECK-NEXT: memref.copy %[[a]], %[[b]]
// CHECK-NEXT: bufferization.dealloc (%[[a]] : memref<4xf32>)
// CHECK-NEXT: memref.copy %[[b]], %[[out:.*]] :
// CHECK-NEXT: bufferization.dealloc (%[[b]] : memref<4xf32>)
// CHECK-NEXT: memref.copy %[[in]], %[[out]]
// CHECK-NEXT: return
func.func @last_use(%in: memref<4xf32>, %out: memref<4xf32>) {
  %true = arith.constant true
  %a = memref.alloc() : memref<4xf32>
  %b = memref.alloc() : memref<4xf32>
  memref.copy %in, %a : memref<4xf32> to memref<4xf32>
  memref.copy %a, %b : memref<4xf32> to memref<4xf32>
  memref.copy %b, %out : memref<4xf32> to memref<4xf32>
  memref.copy %in, %out : memref<4xf32> to memref<4xf32>
  bufferization.dealloc (%a : memref<4xf32>) if (%true)
  bufferization.dealloc (%b : memref<4xf32>) if (%true)
  return
}

// A use through a view, or inside a nested region, keeps the buffer alive.
// CHECK: func.func @view_and_region
// CHECK: %[[a:.*]] = memref.alloc() : memref<4xf32>
// CHECK: %[[view:.*]] = memref.subview %[[a]]
// CHECK: scf.for
// CHECK: memref.load %[[view]]
// CHECK: }
// CHECK-NEXT: bufferization.dealloc (%[[a]] : memref<4xf32>)
// CHECK-NEXT: memref.copy
// CHECK-NEXT: return
func.func @view_and_region(%in: memref<4xf32>, %out: memref<2xf32>) {
  %true = arith.constant true
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %a = memref.alloc() : memref<4xf32>
  memref.copy %in, %a : memref<4xf32> to memref<4xf32>
  %view = memref.subview %a[0] [2] [1] : memref<4xf32> to memref<2xf32, strided<[1]>>
  scf.for %i = %c0 to %c2 step %c1 {
    %x = memref.load %view[%i] : memref<2xf32, strided<[1]>>
    memref.store %x, %out[%i] : memref<2xf32>
  }
  memref.copy %in, %in : memref<4xf32> to memref<4xf32>
  bufferization.dealloc (%a : memref<4xf32>) if (%true)
  return
}

// A conditional deallocation and a deallocation of a buffer that the function
// did not allocate stay where they are.
// CHECK: func.func @unchanged
// CHECK: %[[a:.*]] = memref.alloc() : memref<4xf32>
// CHECK: memref.copy %[[in:.*]], %[[a]]
// CHECK-NEXT: memref.copy %[[in]], %{{.*}} :
// CHECK-NEXT: bufferization.dealloc (%[[a]] : memref<4xf32>) if (%{{.*}})
// CHECK-NEXT: bufferization.dealloc (%[[in]] : memref<4xf32>)
// CHECK-NEXT: return
func.func @unchanged(%in: memref<4xf32>, %out: memref<4xf32>, %cond: i1) {
  %true = arith.constant true
  %a = memref.alloc() : memref<4xf32>
  memref.copy %in, %a : memref<4xf32> to memref<4xf32>
  memref.copy %in, %out : memref<4xf32> to memref<4xf32>
  bufferization.dealloc (%a : memref<4xf32>) if (%cond)
  bufferization.dealloc (%in : memref<4xf32>) if (%true)
  return
}
