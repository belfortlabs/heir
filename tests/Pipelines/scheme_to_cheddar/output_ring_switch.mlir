// RUN: heir-opt %s --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=16384 output-ring-switch=true" --scheme-to-cheddar="entry-function=logits runtime=cyclops" --cheddar-to-emitc --cheddar-emitc-entry-interface="runtime=cyclops" > %t
// RUN: heir-translate %t --mlir-to-cpp --file-id=client_source | FileCheck %s --check-prefix=CLIENT
// RUN: heir-translate %t --mlir-to-cpp --file-id=server_source | FileCheck %s --check-prefix=SERVER
// RUN: heir-translate %t --mlir-to-cpp --file-id=client_header | FileCheck %s --check-prefix=HEADER
// RUN: heir-translate %t --mlir-to-cpp --file-id=server_header | FileCheck %s --check-prefix=HEADER
// RUN: heir-opt %s --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="min-slot-count=16384 output-ring-switch=true" --scheme-to-cheddar="entry-function=logits runtime=cyclops insert-debug-handler-calls=true" --cheddar-to-emitc --cheddar-emitc-entry-interface="runtime=cyclops" | heir-translate --mlir-to-cpp --file-id=server_source | FileCheck %s --check-prefix=DEBUG
// REQUIRES: cyclops-planner

// Four results repeat every four slots of N = 2^15, so the server returns
// them in the ring of degree 2^13 (the smallest that keeps log2(q0 * P)
// within 128-bit security), and the client prepares the ring-switch key and
// decrypts and decodes in that ring.

// CLIENT: heir::cyclops::outputRingContext<ClientContext<word>>({{v[0-9]+}}->param_, [[LOGN:[0-9]+]]), true, ::cyclops::prng::Backend::kShake128, false, {{v[0-9]+}}->GetSecretSeed()); heir_output_ring.Decrypt(
// CLIENT: heir::cyclops::outputRingEncoder<ClientContext<word>>({{v[0-9]+}}, [[LOGN]])
// CLIENT: .at(_i % {{v[0-9]+}}.size())
// CLIENT: KeyPair KeyGen(
// CLIENT: PrepareRotationKey(GetKeyRequest(
// CLIENT-NEXT: heir::cyclops::outputRingContext<ClientContext<word>>({{v[0-9]+}}->param_, [[LOGN]]), true, ::cyclops::prng::Backend::kShake128, false, {{v[0-9]+}}.storage->GetSecretSeed()); {{v[0-9]+}}.storage->PrepareRingSwitchKeys(heir_output_ring, std::vector<int>{0}); }

// SERVER: heir::cyclops::ringSwitch<Context<word>>(*{{.*}}, 13);

// Debug checkpoints stop before the switch: the client decrypts them with the
// key of the full ring.
// DEBUG: heir::cyclops::emitCheckpoint
// DEBUG: heir::cyclops::ringSwitch<Context<word>>
// DEBUG-NOT: emitCheckpoint
// DEBUG: return

// Both sides serialize the result with the parameter of that ring.
// HEADER: inline const Parameter<word>& OutputParameter(const Context& context, std::size_t output) { static constexpr int kLogDegrees[] = {13};

func.func @logits(%input: tensor<4xf32> {secret.secret}) -> tensor<4xf32> {
  %result = arith.mulf %input, %input : tensor<4xf32>
  return %result : tensor<4xf32>
}
