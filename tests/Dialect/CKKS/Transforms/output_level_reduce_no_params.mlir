// RUN: heir-opt --verify-diagnostics --ckks-output-level-reduce %s | FileCheck %s

// A module with neither cheddar.parameter_set nor ckks.schemeParam: the pass
// warns and leaves the module unchanged instead of failing.

// expected-warning@below {{output-level-reduce found neither cheddar.parameter_set nor ckks.schemeParam, so the results keep their levels}}
module {
  // CHECK: func.func public @plain(%[[ARG:.*]]: f32) -> f32
  // CHECK-NEXT: return %[[ARG]]
  func.func public @plain(%arg0: f32) -> f32 attributes {heir.interface = {func_name = "plain", roles = ["entry", "server.evaluate"]}} {
    return %arg0 : f32
  }
  func.func @plain__decrypt__result0(%arg0: f32) -> f32 attributes {heir.interface = {func_name = "plain", index = 0 : i64, roles = ["client.decrypt"]}} {
    return %arg0 : f32
  }
}
