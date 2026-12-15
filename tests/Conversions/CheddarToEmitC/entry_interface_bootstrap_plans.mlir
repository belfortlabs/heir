// RUN: heir-opt %s --cheddar-emitc-entry-interface > %t
// RUN: heir-translate %t --mlir-to-cpp --file-id=client_source | FileCheck %s
// RUN: heir-translate %t --mlir-to-cpp --file-id=client_header | FileCheck %s --check-prefix=CLIENT-H

// A program that bootstraps to levels 2 and 4 below its profile's output
// level: the client prepares each landing profile's keys as a bootstrap plan
// on the Parameter the family lays out for it.
// CLIENT-H: EvaluationKeyRequest GetKeyRequest();
// CLIENT-H: EvaluationKeyRequest GetBootstrapPlanKeyRequest2();
// CLIENT-H: EvaluationKeyRequest GetBootstrapPlanKeyRequest4();

// CHECK: struct KeyRequest { int family, rot_idx, level, key_mode, num_aux; };
// CHECK: constexpr std::array<KeyRequest, 2> kEvaluationKeys
// CHECK: EvaluationKeyRequest GetKeyRequest(
// CHECK: for (const KeyRequest& key : kEvaluationKeys) {
// CHECK-NOT: struct KeyRequest
// CHECK: constexpr std::array<KeyRequest, 2> kEvaluationKeysBoot2{{[{][{]}}{0, 3, 12, 2, -1}, {1, 0, 12, 1, -1}}};
// CHECK: EvaluationKeyRequest GetBootstrapPlanKeyRequest2(
// CHECK: for (const KeyRequest& key : kEvaluationKeysBoot2) {
// CHECK: constexpr std::array<KeyRequest, 1> kEvaluationKeysBoot4{{[{][{]}}{0, 6, 13, 2, -1}}};
// CHECK: EvaluationKeyRequest GetBootstrapPlanKeyRequest4(
// CHECK: for (const KeyRequest& key : kEvaluationKeysBoot4) {
// CHECK: PrepareRotationKey(GetKeyRequest(),
// CHECK-NEXT: PrepareBootstrapPlanKeys(ParseParameter<word>(nlohmann::json::parse({{.*}}->param_.FamilyDefinition()), "2lvl").parameter, GetBootstrapPlanKeyRequest2());
// CHECK-NEXT: PrepareBootstrapPlanKeys(ParseParameter<word>(nlohmann::json::parse({{.*}}->param_.FamilyDefinition()), "4lvl").parameter, GetBootstrapPlanKeyRequest4());

!ctx = !emitc.ptr<!emitc.opaque<"Context<word>">>
!client_ctx = !emitc.ptr<!emitc.opaque<"ClientContext<word>">>
!ctx_owner = !emitc.opaque<"std::shared_ptr<ClientContext<word>>&">
!ctx_const = !emitc.opaque<"const std::shared_ptr<ClientContext<word>>&">
!server_owner = !emitc.opaque<"std::shared_ptr<Context<word>>&">
!ui = !emitc.ptr<!emitc.opaque<"UserInterface<word>">>
!ui_owner = !emitc.opaque<"std::unique_ptr<UserInterface<word>>&">
!evk_map = !emitc.opaque<"const EvkMap<word>&">
!ct = !emitc.array<1x!emitc.opaque<"Ciphertext<word>">>
!ct_const = !emitc.array<1x!emitc.opaque<"const Ciphertext<word>">>
!float = !emitc.ptr<f32>

module attributes {cheddar.runtime = "cyclops"} {
func.func private @shared_layout() { return }
func.func @prepare() attributes {heir.interface = {func_name = "entry", roles = ["server.preprocessing"]}} {
  call @shared_layout() : () -> ()
  return
}
func.func @entry__setup(%out: !ctx_owner {bufferize.result})
    attributes {
      // What cheddar-plan-evaluation-keys leaves behind: one key per line as
      // (family, rotation, level, key mode, required aux count). Two rotations,
      // one conjugation and one multiplication.
      cheddar.evaluation_keys = array<i64:
        0, 5, 7, 2, 3,
        2, 0, 7, 1, -1>,
      // The keys of the bootstraps landing at levels 2 and 4, each in the
      // levels of its own profile's chain.
      cheddar.bootstrap_plan_keys = [
        {level = 2 : i64, keys = array<i64: 0, 3, 12, 2, -1, 1, 0, 12, 1, -1>},
        {level = 4 : i64, keys = array<i64: 0, 6, 13, 2, -1>}],
      heir.interface = {func_name = "entry", roles = ["client.setup"]}
    } { return }
func.func @entry__server_setup(%out: !server_owner {bufferize.result})
    attributes {heir.interface = {func_name = "entry", roles = ["server.setup"]}} { return }
func.func @entry__keygen(%ctx: !ctx_const, %out: !ui_owner {bufferize.result})
    attributes {heir.interface = {func_name = "entry", roles = ["client.keygen"]}} { return }
func.func @entry(%input: !ct_const, %flag: i1,
    %zero: !ct_const {client.enc_zero_arg = {func_name = "entry", index = 0 : i64}},
    %out0: !ct {bufferize.result}, %out1: !ct {bufferize.result})
    attributes {heir.interface = {func_name = "entry", input_types = [tensor<4xf32>, i1], result_types = [tensor<4xf32>, tensor<4xf32>], roles = ["entry", "server.evaluate"]}} { return }
func.func @encrypt(%ui: !ui {cheddar.support = "user_interface"}, %input: !float, %out: !ct {bufferize.result})
    attributes {heir.interface = {func_name = "entry", index = 0 : i64, roles = ["client.encrypt"]}} {
  call @shared_layout() : () -> ()
  return
}
func.func @encrypt_zero(%ui: !ui {cheddar.support = "user_interface"}, %out: !ct {bufferize.result})
    attributes {heir.interface = {func_name = "entry", index = 0 : i64, roles = ["client.encrypt_zero"]}} { return }
func.func @decrypt0(%ui: !ui {cheddar.support = "user_interface"}, %input: !ct_const, %out: !float {bufferize.result})
    attributes {heir.interface = {func_name = "entry", index = 0 : i64, roles = ["client.decrypt"]}} { return }
func.func @decrypt1(%ui: !ui {cheddar.support = "user_interface"}, %input: !ct_const, %out: !float {bufferize.result})
    attributes {heir.interface = {func_name = "entry", index = 1 : i64, roles = ["client.decrypt"]}} { return }

func.func @entry__encrypt_inputs(%ctx: !client_ctx {cheddar.support = "client_context"}, %ui: !ui {cheddar.support = "user_interface"},
    %input: !float {cheddar.entry_input = 0 : i64},
    %out: !ct {bufferize.result}, %zero: !ct {bufferize.result})
    attributes {heir.interface = {func_name = "entry", roles = ["facade.encrypt"]}} {
  emitc.call_opaque "encrypt"() : () -> ()
  emitc.call_opaque "encrypt_zero"() : () -> ()
  return
}
func.func @entry__decrypt_outputs(%ctx: !client_ctx {cheddar.support = "client_context"}, %ui: !ui {cheddar.support = "user_interface"},
    %input0: !ct_const, %input1: !ct_const,
    %out0: !float {bufferize.result}, %out1: !float {bufferize.result})
    attributes {heir.interface = {func_name = "entry", roles = ["facade.decrypt"]}} {
  emitc.call_opaque "decrypt0"() : () -> ()
  emitc.call_opaque "decrypt1"() : () -> ()
  return
}
func.func @entry__evaluate(%ctx: !ctx {cheddar.support = "context"}, %evk_map: !evk_map {cheddar.support = "evk_map"},
    %input: !ct_const {cheddar.entry_input = 0 : i64}, %flag: i1 {cheddar.entry_input = 1 : i64}, %zero: !ct_const,
    %out0: !ct {bufferize.result}, %out1: !ct {bufferize.result})
    attributes {heir.interface = {func_name = "entry", roles = ["facade.evaluate"]}} {
  emitc.call_opaque "entry"() : () -> ()
  return
}
func.func @entry__preprocess(%ctx: !ctx {cheddar.support = "context"})
    attributes {heir.interface = {func_name = "entry", roles = ["facade.preprocess"]}} {
  emitc.call_opaque "prepare"() : () -> ()
  return
}
}
