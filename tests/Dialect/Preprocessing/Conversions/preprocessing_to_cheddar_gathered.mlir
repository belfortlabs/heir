// RUN: heir-opt --preprocessing-to-cheddar %s | FileCheck %s

// Preprocessed plaintexts that are gathered into a tensor and read one element
// at a time are borrowed from the storage: the gathered elements are adjacent
// slots, so the element a reader selects is the storage slot at the first
// element's offset plus the reader's index. No tensor of plaintexts is built,
// which would copy the move-only payloads.

!storage = !preprocessing.storage<tensor<!cheddar.plaintext>>

func.func @store(%encoder: !cheddar.encoder, %input: tensor<4xf64>) -> !storage {
  %storage = preprocessing.empty : !storage
  %empty0 = tensor.empty() : tensor<!cheddar.plaintext>
  %pt0 = cheddar.encode %encoder, %input, %empty0 <level = 1 : i64> : (!cheddar.encoder, tensor<4xf64>, tensor<!cheddar.plaintext>) -> tensor<!cheddar.plaintext>
  preprocessing.store %pt0, %storage[] site 0 <tensor<!cheddar.plaintext>> : tensor<!cheddar.plaintext>, !storage
  %empty1 = tensor.empty() : tensor<!cheddar.plaintext>
  %pt1 = cheddar.encode %encoder, %input, %empty1 <level = 1 : i64> : (!cheddar.encoder, tensor<4xf64>, tensor<!cheddar.plaintext>) -> tensor<!cheddar.plaintext>
  preprocessing.store %pt1, %storage[] site 1 <tensor<!cheddar.plaintext>> : tensor<!cheddar.plaintext>, !storage
  %empty2 = tensor.empty() : tensor<!cheddar.plaintext>
  %pt2 = cheddar.encode %encoder, %input, %empty2 <level = 1 : i64> : (!cheddar.encoder, tensor<4xf64>, tensor<!cheddar.plaintext>) -> tensor<!cheddar.plaintext>
  preprocessing.store %pt2, %storage[] site 2 <tensor<!cheddar.plaintext>> : tensor<!cheddar.plaintext>, !storage
  return %storage : !storage
}

// CHECK: func.func @load_gathered(%[[CTX:.*]]: !context, %[[CTS:.*]]: tensor<2x!ciphertext>, %[[STORAGE:.*]]: memref<3x!plaintext>)
// CHECK-NOT: tensor<2x!plaintext>
// CHECK: affine.for %[[I:.*]] = 0 to 2
// CHECK: %[[OFFSET:.*]] = arith.constant 1 : index
// CHECK: %[[INDEX:.*]] = arith.addi %[[OFFSET]], %[[I]] : index
// CHECK: %[[SLOT:.*]] = memref.subview %[[STORAGE]][%[[INDEX]]] [1] [1]
// CHECK: cheddar.mult_plain %[[CTX]], %{{.*}}, %[[SLOT]]
// CHECK-NOT: tensor<2x!plaintext>
func.func @load_gathered(%ctx: !cheddar.context, %cts: tensor<2x!cheddar.ciphertext>, %storage: !storage) -> tensor<2x!cheddar.ciphertext> {
  %pt1 = preprocessing.load %storage[] site 1 <tensor<!cheddar.plaintext>> : !storage, tensor<!cheddar.plaintext>
  %pt2 = preprocessing.load %storage[] site 2 <tensor<!cheddar.plaintext>> : !storage, tensor<!cheddar.plaintext>
  %empty = tensor.empty() : tensor<2x!cheddar.plaintext>
  %gather0 = tensor.insert_slice %pt1 into %empty[0] [1] [1] : tensor<!cheddar.plaintext> into tensor<2x!cheddar.plaintext>
  %gather1 = tensor.insert_slice %pt2 into %gather0[1] [1] [1] : tensor<!cheddar.plaintext> into tensor<2x!cheddar.plaintext>
  %results = tensor.empty() : tensor<2x!cheddar.ciphertext>
  %out = affine.for %i = 0 to 2 iter_args(%acc = %results) -> (tensor<2x!cheddar.ciphertext>) {
    %ct = tensor.extract_slice %cts[%i] [1] [1] : tensor<2x!cheddar.ciphertext> to tensor<!cheddar.ciphertext>
    %pt = tensor.extract_slice %gather1[%i] [1] [1] : tensor<2x!cheddar.plaintext> to tensor<!cheddar.plaintext>
    %dest = tensor.empty() : tensor<!cheddar.ciphertext>
    %product = cheddar.mult_plain %ctx, %ct, %pt, %dest : (!cheddar.context, tensor<!cheddar.ciphertext>, tensor<!cheddar.plaintext>, tensor<!cheddar.ciphertext>) -> tensor<!cheddar.ciphertext>
    %next = tensor.insert_slice %product into %acc[%i] [1] [1] : tensor<!cheddar.ciphertext> into tensor<2x!cheddar.ciphertext>
    affine.yield %next : tensor<2x!cheddar.ciphertext>
  }
  return %out : tensor<2x!cheddar.ciphertext>
}
