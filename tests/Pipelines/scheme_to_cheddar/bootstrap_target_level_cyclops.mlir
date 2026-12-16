// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="enable-arithmetization=false min-slot-count=32768 greedy-level-budget=15 cheddar-parameter-file=%S/../../Parameters/cyclops/param_35.json cheddar-bootstrap-profile=14lvl" --scheme-to-cheddar="entry-function=two_levels runtime=cyclops" %s | FileCheck %s
// RUN: heir-opt --annotate-module="backend=cheddar scheme=ckks" --mlir-to-ckks="enable-arithmetization=false min-slot-count=32768 greedy-level-budget=15 cheddar-parameter-file=%S/../../Parameters/cyclops/param_35.json cheddar-bootstrap-profile=14lvl" --scheme-to-cheddar="entry-function=two_levels runtime=cyclops" --cheddar-to-emitc --cheddar-emitc-entry-interface=runtime=cyclops %s > %t
// RUN: heir-translate %t --mlir-to-cpp --file-id=server_source | FileCheck %s --check-prefix=SERVER
// RUN: heir-translate %t --mlir-to-cpp --file-id=client_source | FileCheck %s --check-prefix=CLIENT
// REQUIRES: cyclops-planner

// Two bootstraps on the 14lvl profile of the param_35.json family, each
// followed by a level reduction: one to level 4, one to level 9. Both levels
// have a profile in the family, so each bootstrap lands there directly through
// BootContext::GetOutputLevelProfile, and the client prepares the keys of each
// landing profile, in the levels of that profile's own chain, as a bootstrap
// plan. No bootstrap stays on the 14lvl profile, so the client requests none
// of that profile's bootstrap keys. The management is given explicitly: greedy
// management bootstraps to the top of the chain and needs no level reduction
// after a bootstrap.

// No level reduction is left on the result of either bootstrap.
// CHECK: func.func @two_levels(
// CHECK: %[[X4:[^ ]+]] = cheddar.boot
// CHECK-SAME: {level = 4 : i64}
// CHECK-NOT: cheddar.level_down{{.*}} %[[X4]]{{[ ,:]}}
// CHECK: %[[Y9:[^ ]+]] = cheddar.boot
// CHECK-SAME: {level = 9 : i64}
// CHECK-NOT: cheddar.level_down{{.*}} %[[Y9]]{{[ ,:]}}
// CHECK: func.func @two_levels__server_setup
// CHECK: cheddar.make_parameter
// CHECK-SAME: family = #cheddar.parameter_family<
// CHECK-SAME: profile = "14lvl", outputLevels = [4, 9]>
// CHECK: cheddar.prepare_bootstrap_context
// CHECK-SAME: outputLevels = array<i64: 4, 9>
// CHECK: func.func @two_levels__setup
// CHECK-SAME: cheddar.bootstrap_plan_keys = [{keys = array<i64: 0, 1, 7, 2, 10,
// CHECK-SAME: level = 4 : i64}, {keys = array<i64: 0, 1, 12, 2, 16,
// CHECK-SAME: level = 9 : i64}]
// CHECK-SAME: cheddar.evaluation_keys = array<i64>,

// SERVER: GetOutputLevelProfile(4)->Boot(
// SERVER: GetOutputLevelProfile(9)->Boot(
// The family definition is a raw string literal over several lines.
// SERVER: static Parameter<word> cheddar_param = ParseParameter<word>(bootstrap_layout::BindProfiles(nlohmann::json::parse(R"heir_family(
// SERVER: )heir_family", nullptr, true, true), {GetBootstrapProfile("14lvl"), GetBootstrapProfile("4lvl"), GetBootstrapProfile("9lvl")}), "14lvl").parameter;
// SERVER: GetOutputLevelProfile(4)->PrepareHomomorphicDFT(32768, BootVariant::kImaginaryRemoving);
// SERVER: GetOutputLevelProfile(9)->PrepareHomomorphicDFT(32768, BootVariant::kImaginaryRemoving);

// CLIENT: struct KeyRequest
// CLIENT-NEXT: constexpr std::array<KeyRequest, 111> kEvaluationKeysBoot4{{[{][{]}}{0, 1, 7, 2, 10},
// CLIENT: constexpr std::array<KeyRequest, 111> kEvaluationKeysBoot9{{[{][{]}}{0, 1, 12, 2, 16},
// CLIENT: PrepareRotationKey(GetKeyRequest(),
// CLIENT-NEXT: PrepareBootstrapPlanKeys(ParseParameter<word>(nlohmann::json::parse({{.*}}->param_.FamilyDefinition()), "4lvl").parameter, GetBootstrapPlanKeyRequest4());
// CLIENT-NEXT: PrepareBootstrapPlanKeys(ParseParameter<word>(nlohmann::json::parse({{.*}}->param_.FamilyDefinition()), "9lvl").parameter, GetBootstrapPlanKeyRequest9());

!ty = tensor<32768xf32>
func.func @two_levels(%x: !ty {secret.secret}, %y: !ty {secret.secret}) -> !ty {
  %x0 = mgmt.level_reduce %x {levelToDrop = 14 : i64} : !ty
  %xb = mgmt.bootstrap %x0 : !ty
  %x4 = mgmt.level_reduce %xb {levelToDrop = 10 : i64} : !ty
  %y0 = mgmt.level_reduce %y {levelToDrop = 14 : i64} : !ty
  %yb = mgmt.bootstrap %y0 : !ty
  %y9 = mgmt.level_reduce %yb {levelToDrop = 5 : i64} : !ty
  %s9 = arith.addf %y9, %y9 : !ty
  %r = arith.addf %x4, %s9 : !ty
  return %r : !ty
}
