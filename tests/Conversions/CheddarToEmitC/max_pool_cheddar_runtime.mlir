// RUN: not heir-opt --cheddar-bufferize --convert-to-emitc=filter-dialects=cheddar %s 2>&1 | FileCheck %s

// Only the Cyclops runtime has a max pool kernel.

// CHECK: requires the Cyclops runtime

!pool = tensor<!cheddar.max_pool>

module {
  func.func @prepare_max_pool(%ctx: !cheddar.boot_context) -> !pool {
    %dest = tensor.empty() : !pool
    %0 = cheddar.prepare_max_pool %ctx, %dest {num_slots = 64 : i64, input_length = 32 : i64, window_size = 2 : i64, stride = 2 : i64, dilation = 1 : i64, ceil_mode = false, level = 4 : i64, levelConsumption = 3 : i64, value_bound = 0.5 : f64} : (!cheddar.boot_context, !pool) -> !pool
    return %0 : !pool
  }
}
