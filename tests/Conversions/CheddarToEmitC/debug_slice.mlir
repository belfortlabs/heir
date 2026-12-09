// RUN: heir-opt --cheddar-to-emitc %s | FileCheck --implicit-check-not=memref.expand_shape %s

// A debug call on a one-element slice of a ciphertext array passes the
// selected ciphertext, without an element count.

!ciphertext = !cheddar.ciphertext
!handler = !cheddar.debug_handler

func.func private @__heir_debug_0(!handler {cheddar.support = "debug_handler"}, tensor<1x!ciphertext> {bufferization.access = "read"})

// CHECK: func.func @debug_slice
// CHECK-SAME: %[[IN:[a-zA-Z0-9_]+]]: !emitc.array<4x!emitc.opaque<"const Ciphertext<word>">>
// CHECK: %[[ELEMENT:.*]] = emitc.subscript %[[IN]][%{{.*}}]
// CHECK: emitc.call_opaque "heir::cyclops::emitCheckpoint"(%{{.*}}, %[[ELEMENT]])
// CHECK-SAME: args = [0 : index, 1 : index, #emitc.opaque<"\22slice\22">
func.func @debug_slice(%handler: !handler, %in: tensor<4x!ciphertext>) {
  %slice = tensor.extract_slice %in[0] [1] [1]
      : tensor<4x!ciphertext> to tensor<1x!ciphertext>
  func.call @__heir_debug_0(%handler, %slice) {debug.name = "slice"}
      : (!handler, tensor<1x!ciphertext>) -> ()
  return
}
