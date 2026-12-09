// RUN: heir-opt --relu-normalization %s | FileCheck %s
// RUN: heir-opt --relu-normalization=mode=per-tensor %s | FileCheck %s --check-prefix=TENSOR
// RUN: heir-opt --relu-normalization=rung=composite %s | FileCheck %s --check-prefix=COMPOSITE

// The bound of a channel is 1.25 times the largest magnitude of its input.
// The typical input is mean |x| / bound = 0.08, so the cheapest approximation
// with an error of at most 0.1 * 0.08 is the polynomial of degree 31.

// CHECK: func.func @per_channel
// CHECK: %[[x:.*]] = arith.addf %{{.*}}, %{{.*}} : tensor<1x2x1x2xf32>
// CHECK-DAG: %[[inverse:.*]] = arith.constant dense<{{\[\[\[\[}}2.000000e-01, 2.000000e-01]], {{\[\[}}1.000000e-01, 1.000000e-01]]]]>
// CHECK-DAG: %[[scale:.*]] = arith.constant dense<{{\[\[\[\[}}5.000000e+00, 5.000000e+00]], {{\[\[}}1.000000e+01, 1.000000e+01]]]]>
// CHECK: %[[scaled:.*]] = arith.mulf %[[x]], %[[inverse]]
// CHECK: %[[relu:.*]] = arith.maximumf %[[scaled]], %{{.*}} {degree = 31 : i32, domain_lower = -1.000000e+00 : f64, domain_upper = 1.000000e+00 : f64, relu_method = "polynomial"}
// CHECK: %[[result:.*]] = arith.mulf %[[relu]], %[[scale]]
// CHECK: return %[[result]]

// TENSOR: func.func @per_channel
// TENSOR-DAG: arith.constant dense<1.000000e-01> : tensor<1x2x1x2xf32>
// TENSOR-DAG: arith.constant dense<1.000000e+01> : tensor<1x2x1x2xf32>

// COMPOSITE: func.func @per_channel
// COMPOSITE: arith.maximumf {{.*}} {domain_lower = -1.000000e+00 : f64, domain_upper = 1.000000e+00 : f64, relu_method = "composite"}
func.func @per_channel(%a: tensor<1x2x1x2xf32>, %b: tensor<1x2x1x2xf32>) -> tensor<1x2x1x2xf32> {
  %zero = arith.constant dense<0.0> : tensor<1x2x1x2xf32>
  %x = arith.addf %a, %b {calib_out_channel_dim = 1 : i64, calib_out_channel_min = [-4.0, -2.0], calib_out_channel_max = [3.0, 8.0], calib_out_abs_mean = [0.4, 0.8]} : tensor<1x2x1x2xf32>
  %0 = arith.maximumf %x, %zero : tensor<1x2x1x2xf32>
  return %0 : tensor<1x2x1x2xf32>
}

// Statistics for the whole tensor.

// CHECK: func.func @whole_tensor
// CHECK-DAG: arith.constant dense<2.000000e-01> : tensor<4xf32>
// CHECK-DAG: arith.constant dense<5.000000e+00> : tensor<4xf32>
// CHECK: arith.maximumf {{.*}} {degree = 5 : i32,
func.func @whole_tensor(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %x = arith.addf %a, %b {calib_out_channel_dim = -1 : i64, calib_out_channel_min = [-4.0], calib_out_channel_max = [3.0], calib_out_abs_mean = [2.0]} : tensor<4xf32>
  %0 = arith.maximumf %x, %zero : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// A clamp is the difference of two ReLUs. The statistics of the input are
// those of the sum shifted by the constant: [-5, 11], so the lower ReLU has
// bound 1.25 * 11 and the upper, of x - 6, has bound 1.25 * 11 too.

// CHECK: func.func @relu6
// CHECK: %[[sum:.*]] = arith.addf %{{.*}}, %{{.*}} : tensor<4xf32>
// CHECK: %[[x:.*]] = arith.addf %[[sum]], %{{.*}} : tensor<4xf32>
// CHECK: %[[scaled:.*]] = arith.mulf %[[x]]
// CHECK: %[[lower:.*]] = arith.maximumf %[[scaled]]
// CHECK: %[[lower_scaled:.*]] = arith.mulf %[[lower]]
// CHECK: %[[shifted:.*]] = arith.subf %[[x]]
// CHECK: %[[shifted_scaled:.*]] = arith.mulf %[[shifted]]
// CHECK: %[[upper:.*]] = arith.maximumf %[[shifted_scaled]]
// CHECK: %[[upper_scaled:.*]] = arith.mulf %[[upper]]
// CHECK: %[[result:.*]] = arith.subf %[[lower_scaled]], %[[upper_scaled]]
// CHECK: return %[[result]]
func.func @relu6(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %one = arith.constant dense<1.0> : tensor<4xf32>
  %six = arith.constant dense<6.0> : tensor<4xf32>
  %sum = arith.addf %a, %b {calib_out_channel_dim = -1 : i64, calib_out_channel_min = [-6.0], calib_out_channel_max = [10.0], calib_out_abs_mean = [2.0]} : tensor<4xf32>
  %x = arith.addf %sum, %one : tensor<4xf32>
  %0 = arith.maximumf %x, %zero : tensor<4xf32>
  %1 = arith.minimumf %0, %six : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// An upper bound that the input never reached on the calibration inputs
// needs no approximation.

// CHECK: func.func @unreached_bound
// CHECK: arith.maximumf
// CHECK-NOT: arith.maximumf
// CHECK-NOT: arith.minimumf
// CHECK: return
func.func @unreached_bound(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %six = arith.constant dense<6.0> : tensor<4xf32>
  %x = arith.addf %a, %b {calib_out_channel_dim = -1 : i64, calib_out_channel_min = [-4.0], calib_out_channel_max = [3.0], calib_out_abs_mean = [2.0]} : tensor<4xf32>
  %0 = arith.maximumf %x, %zero : tensor<4xf32>
  %1 = arith.minimumf %0, %six : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// A function without a domain gets the range of its input, widened.

// CHECK: func.func @domain
// CHECK: math.exp %{{.*}} {domain_lower = -5.000000e+00 : f64, domain_upper = 5.000000e+00 : f64}
func.func @domain(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %x = arith.addf %a, %b {calib_out_channel_dim = -1 : i64, calib_out_channel_min = [-4.0], calib_out_channel_max = [4.0], calib_out_abs_mean = [2.0]} : tensor<4xf32>
  %0 = math.exp %x : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// A ReLU without statistics is left as it is.

// CHECK: func.func @no_statistics
// CHECK-NOT: arith.mulf
// CHECK: arith.maximumf {{.*}} {degree = 63 : i32, domain_lower = -3.000000e+00 : f64, domain_upper = 3.000000e+00 : f64}
func.func @no_statistics(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %0 = arith.maximumf %x, %zero {degree = 63 : i32, domain_lower = -3.0 : f64, domain_upper = 3.0 : f64} : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Statistics of the input on the ReLU itself are used when its producer has
// none.

// CHECK: func.func @input_statistics
// CHECK-SAME: %[[x:.*]]: tensor<4xf32>
// CHECK: %[[scaled:.*]] = arith.mulf %[[x]]
// CHECK: arith.maximumf %[[scaled]], %{{.*}} {degree = 5 : i32,
func.func @input_statistics(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = arith.constant dense<0.0> : tensor<4xf32>
  %0 = arith.maximumf %x, %zero {calib_in_channel_dim = -1 : i64, calib_in_channel_min = [-4.0], calib_in_channel_max = [3.0], calib_in_abs_mean = [2.0], degree = 63 : i32, domain_lower = -8.0 : f64, domain_upper = 8.0 : f64} : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Statistics of a function argument, and of a transposed value: the channels
// move with their dimension.

// CHECK: func.func @argument
// CHECK-NOT: calib.
// CHECK: %[[transposed:.*]] = linalg.transpose
// CHECK: arith.constant dense<{{\[\[}}2.000000e-01, 1.000000e-01], {{\[}}2.000000e-01, 1.000000e-01]]> : tensor<2x2xf32>
// CHECK: %[[scaled:.*]] = arith.mulf %[[transposed]]
// CHECK: arith.maximumf %[[scaled]]
func.func @argument(%x: tensor<2x2xf32> {calib.out_channel_dim = 0 : i64, calib.out_channel_min = [-4.0, -2.0], calib.out_channel_max = [3.0, 8.0], calib.out_abs_mean = [0.4, 0.8]}) -> tensor<2x2xf32> {
  %zero = arith.constant dense<0.0> : tensor<2x2xf32>
  %init = tensor.empty() : tensor<2x2xf32>
  %t = linalg.transpose ins(%x : tensor<2x2xf32>) outs(%init : tensor<2x2xf32>) permutation = [1, 0]
  %0 = arith.maximumf %t, %zero : tensor<2x2xf32>
  return %0 : tensor<2x2xf32>
}

// The maximum of two values is the second plus the ReLU of their difference,
// whose range the front end recorded as [-2, 3]: bound 1.25 * 3.

// CHECK: func.func @maximum_of_two
// CHECK: %[[a:.*]] = arith.addf %{{.*}}, %{{.*}} : tensor<4xf32>
// CHECK: %[[b:.*]] = arith.subf %{{.*}}, %{{.*}} : tensor<4xf32>
// CHECK: %[[difference:.*]] = arith.subf %[[a]], %[[b]]
// CHECK: arith.constant dense<3.750000e+00> : tensor<4xf32>
// CHECK: %[[scaled:.*]] = arith.mulf %[[difference]]
// CHECK: %[[relu:.*]] = arith.maximumf %[[scaled]]
// CHECK: %[[relu_scaled:.*]] = arith.mulf %[[relu]]
// CHECK: %[[result:.*]] = arith.addf %[[b]], %[[relu_scaled]]
// CHECK: return %[[result]]
func.func @maximum_of_two(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %a = arith.addf %x, %y {calib_out_channel_dim = -1 : i64, calib_out_channel_min = [-4.0], calib_out_channel_max = [4.0], calib_out_abs_mean = [2.0]} : tensor<4xf32>
  %b = arith.subf %x, %y {calib_out_channel_dim = -1 : i64, calib_out_channel_min = [-4.0], calib_out_channel_max = [4.0], calib_out_abs_mean = [2.0]} : tensor<4xf32>
  %0 = arith.maximumf %a, %b {calib_diff_min = -2.0 : f64, calib_diff_max = 3.0 : f64} : tensor<4xf32>
  return %0 : tensor<4xf32>
}

// The domain of a reciprocal is the range of the divisor and stays positive.

// CHECK: func.func @reciprocal
// CHECK: arith.divf %{{.*}}, %{{.*}} {domain_lower = 4.000000e-01 : f64, domain_upper = 5.000000e+00 : f64}
func.func @reciprocal(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %a = arith.addf %x, %y {calib_out_channel_dim = -1 : i64, calib_out_channel_min = [0.5], calib_out_channel_max = [4.5], calib_out_abs_mean = [2.0]} : tensor<4xf32>
  %0 = arith.divf %x, %a : tensor<4xf32>
  return %0 : tensor<4xf32>
}
