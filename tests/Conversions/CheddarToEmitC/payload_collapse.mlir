// RUN: heir-opt --cheddar-to-emitc %s | FileCheck --implicit-check-not=memref.collapse_shape %s

// Collapsing a one-element ciphertext tensor to a single ciphertext selects
// the element of the payload array.

!ciphertext = !cheddar.ciphertext
!context = !cheddar.context

// CHECK: func.func @collapse_single
// CHECK-SAME: %[[IN:[a-zA-Z0-9_]+]]: !emitc.array<1x!emitc.opaque<"const Ciphertext<word>">>
// CHECK: %[[ELEMENT:.*]] = emitc.subscript %[[IN]][%{{.*}}]
// CHECK: emitc.member_call_opaque %{{.*}} "Add"(%{{.*}}, %[[ELEMENT]], %[[ELEMENT]])
func.func @collapse_single(%ctx: !context, %in: tensor<1x!ciphertext>)
    -> tensor<!ciphertext> {
  %c = tensor.collapse_shape %in [] : tensor<1x!ciphertext> into tensor<!ciphertext>
  %d = tensor.empty() : tensor<!ciphertext>
  %v = cheddar.add %ctx, %c, %c, %d
      : (!context, tensor<!ciphertext>, tensor<!ciphertext>, tensor<!ciphertext>)
      -> tensor<!ciphertext>
  return %v : tensor<!ciphertext>
}
