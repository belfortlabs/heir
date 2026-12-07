// RUN: not heir-opt --cheddar-bufferize --convert-to-emitc=filter-dialects=cheddar %s 2>&1 | FileCheck %s

// Only the Cyclops runtime has a max pool kernel.

// CHECK: requires the Cyclops runtime

!ct = tensor<1x!cheddar.ciphertext>

module {
  func.func @max_pool(%ctx: !cheddar.boot_context, %evk: !cheddar.evk_map, %ct: !ct) -> !ct {
    %dest = tensor.empty() : !ct
    %0 = cheddar.max_pool %ctx, %ct, %evk, %dest {num_slots = 64 : i64, input_length = 32 : i64, window_size = 2 : i64, stride = 2 : i64, dilation = 1 : i64, ceil_mode = false, level = 4 : i64, levelConsumption = 2 : i64, value_bound = 0.5 : f64} : (!cheddar.boot_context, !ct, !cheddar.evk_map, !ct) -> !ct
    return %0 : !ct
  }
}
