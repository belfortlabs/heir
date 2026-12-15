// RUN: heir-opt '--cheddar-configure-crypto-context=entry-function=main use-cyclops-runtime=true' %s | FileCheck %s
// RUN: heir-opt '--cheddar-configure-crypto-context=entry-function=main use-cyclops-runtime=true' --cheddar-bufferize --fold-memref-alias-ops --canonicalize --convert-to-emitc=filter-dialects=cheddar,arith,scf --cheddar-emitc-boundary --reconcile-unrealized-casts %s | FileCheck %s --check-prefix=EMITC

// A module imported from a Cyclops bootstrap family whose bootstrap lands at
// level 0 through the family's "0lvl" profile. The family offers levels 0 and
// 1; the Parameter binds only the profile the program uses.

!boot_context = !cheddar.boot_context
!ciphertext = !cheddar.ciphertext
!evk_map = !cheddar.evk_map
!ui = !cheddar.user_interface

module attributes {
  cheddar.bootstrap_config = #cheddar.bootstrap_config<numCtsLevels = 1, numStcLevels = 0, numEvalModLevels = 0, evalMod = #cheddar.eval_mod<type = "cos_hk_even", degree = 26>>,
  cheddar.parameter_family = #cheddar.parameter_family<definition = "{\22schema\22: 1}", profile = "2lvl", outputLevels = [0, 1]>,
  cheddar.parameter_set = #cheddar.parameter_set<logN = 16, logScale = 35, mainPrimes = [969146369, 1172439041, 958136321], auxPrimes = [964558849, 974258177], terminalPrimes = [30539777, 32899073], levelConfig = [0, 2, 2, 1, 3, 1], wordBits = 32, defaultEncryptionLevel = 1, defaultNumAux = 1, levelSpecificKs = true, maxKeySwitchAux = 2, maxLogPq = 1730.0 : f64, denseHammingWeight = 1024, sparseHammingWeight = 32>,
  ckks.schemeParam = #ckks.scheme_param<logN = 16, Q = [1125899908022273, 35184372121601, 1152921504606994433], P = [1073741827], logDefaultScale = 35>,
  scheme.actual_slot_count = 32768 : i64,
  scheme.requested_slot_count = 8 : i64
} {
  func.func @main(%ctx: !boot_context, %ui: !ui, %ct: tensor<!ciphertext>, %evk: !evk_map) -> tensor<!ciphertext> {
    %dest = bufferization.alloc_tensor() : tensor<!ciphertext>
    %full = cheddar.boot %ctx, %ct, %evk, %dest : (!boot_context, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
    %dest2 = bufferization.alloc_tensor() : tensor<!ciphertext>
    %low = cheddar.boot %ctx, %full, %evk, %dest2 {level = 0 : i64} : (!boot_context, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
    return %low : tensor<!ciphertext>
  }
}

// CHECK: module attributes
// CHECK-NOT: cheddar.parameter_family
// CHECK-SAME: cheddar.uses_parameter_loader
// CHECK: func.func @main__server_setup
// CHECK: cheddar.make_parameter
// CHECK-SAME: family = #cheddar.parameter_family<definition = "{\22schema\22: 1}", profile = "2lvl", outputLevels = [0]>
// CHECK: cheddar.prepare_bootstrap_context
// CHECK-SAME: outputLevels = array<i64: 0>
// CHECK: func.func @main__setup
// CHECK: cheddar.make_parameter
// CHECK-SAME: family = #cheddar.parameter_family<definition = "{\22schema\22: 1}", profile = "2lvl", outputLevels = [0]>

// EMITC: func.func @main(
// EMITC: emitc.member_call_opaque %{{.*}} "Boot"
// EMITC: emitc.verbatim "{}->GetOutputLevelProfile(0)->Boot({}, {}, {});"
// EMITC: func.func @main__server_setup
// EMITC: emitc.verbatim "static Parameter<word> cheddar_param = ParseParameter<word>(bootstrap_layout::BindProfiles(nlohmann::json::parse(R\22heir_family({\22schema\22: 1})heir_family\22, nullptr, true, true), {GetBootstrapProfile(\222lvl\22), GetBootstrapProfile(\220lvl\22)}), \222lvl\22).parameter;"
// EMITC: emitc.verbatim "{}->PrepareEvalMod();"
// EMITC: emitc.verbatim "{}->PrepareHomomorphicDFT(256, BootVariant::kImaginaryRemoving);"
// EMITC: emitc.verbatim "{}->GetOutputLevelProfile(0)->PrepareHomomorphicDFT(256, BootVariant::kImaginaryRemoving);"
