// RUN: heir-opt %s --annotate-module="backend=cheddar scheme=ckks" --torch-linalg-to-ckks="min-slot-count=4096 enable-split-preprocessing=true" --scheme-to-cheddar="entry-function=matvec runtime=cyclops insert-debug-handler-calls=true" --cheddar-to-emitc --cheddar-emitc-entry-interface="runtime=cyclops" | heir-translate --mlir-to-cpp --file-id=server_source | FileCheck %s --implicit-check-not=UserInterface --implicit-check-not=SecretKey
// REQUIRES: cyclops-planner

// With split preprocessing the entry only forwards to matvec__preprocessed,
// which is the function Evaluate calls. The checkpoints of
// insert-debug-handler-calls must be in that function and reach the sink.

// CHECK: matvec__preprocessed(
// CHECK-SAME: const heir::cyclops::DebugSink<word>*
// CHECK: heir::cyclops::emitCheckpoint
// CHECK: heir_debug_0
// CHECK: heir::cyclops::emitCheckpoint
// CHECK: EncryptedOutputs Evaluate
// CHECK-SAME: const DebugSink*

module {
  func.func @matvec(%arg0 : tensor<4xf32> {secret.secret}) -> tensor<8xf32> {
    %matrix = arith.constant dense<[[0.0, 1.0, 2.0, 3.0],
                                    [4.0, 5.0, 6.0, 7.0],
                                    [8.0, 9.0, 10.0, 11.0],
                                    [12.0, 13.0, 14.0, 15.0],
                                    [16.0, 17.0, 18.0, 19.0],
                                    [20.0, 21.0, 22.0, 23.0],
                                    [24.0, 25.0, 26.0, 27.0],
                                    [28.0, 29.0, 30.0, 31.0]]> : tensor<8x4xf32>
    %out = arith.constant dense<0.0> : tensor<8xf32>
    %0 = linalg.matvec ins(%matrix, %arg0 : tensor<8x4xf32>, tensor<4xf32>) outs(%out : tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
