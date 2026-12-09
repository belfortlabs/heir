#ifndef LIB_TRANSFORMS_LINEARKERNEL_RELUNORMALIZATION_TD_
#define LIB_TRANSFORMS_LINEARKERNEL_RELUNORMALIZATION_TD_

include "mlir/Pass/PassBase.td"

def ReluNormalization : Pass<"relu-normalization", "ModuleOp"> {
  let summary = "Scale ReLU inputs to [-1, 1] and choose an approximation per ReLU";
  let description = [{
  Chooses how each ReLU on a tensor is approximated from statistics of its
  input on calibration inputs. An operation whose input has no statistics is
  left alone.

  A front end attaches the statistics of a value to the operation that
  produces it, or to the function argument with the prefix `calib.out_`
  instead of `calib_out_`:

  - `calib_out_channel_dim`: the dimension of the tensor that indexes
    channels, or -1 if the statistics describe the whole tensor.
  - `calib_out_channel_min`, `calib_out_channel_max`: the minimum and maximum
    of the value per channel.
  - `calib_out_abs_mean`: the mean of the absolute value per channel.

  The statistics of a value whose producer has none are derived through
  additions, multiplications by constants, clamps, slices, zero pads,
  reshapes, transposes and casts.

  `arith.maximumf %x, 0` becomes `s * max(x * (1 / s), 0)`. The bound `s` of
  a channel is `margin * max(|min|, |max|)`, per channel or for the whole
  tensor. The approximation of the ReLU on [-1, 1] is the cheapest of a
  single polynomial of degree 5, 15, 31 or 63 and the composite-sign method
  whose worst-case error is at most `tau * r`, where `r` is the median over
  channels of `mean |x| / s`: the error of the approximation relative to the
  typical size of an input. The new ReLU gets the domain [-1, 1] and the
  attributes `degree` and `relu_method` that `polynomial-approximation`
  reads. The two scale multiplications are constants along the channel
  dimension, which `linalg-fuse-linear-ops` folds into neighbouring linear
  operations.

  A clamp `min(max(x, lo), hi)` becomes `lo + max(x - lo, 0) - max(x - hi, 0)`
  and the maximum or minimum of two values one of them plus or minus the ReLU
  of their difference, whose range `calib_diff_min` and `calib_diff_max` on
  the operation narrow. A ReLU whose input range, widened by the margin,
  keeps one sign is removed. A unary `math` or `math_ext` operation and a division by
  a secret without `domain_lower` get the range of their input, widened by
  the margin. The statistics are removed from the module.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
  let options = [
    Option<"mode", "mode", "std::string", "\"per-tensor\"",
           "per-channel or per-tensor bounds.">,
    Option<"margin", "margin", "double", "2.0",
           "Factor applied to the calibrated bound.">,
    Option<"rung", "rung", "std::string", "\"auto\"",
           "auto, deg5, deg15, deg31, deg63 or composite.">,
    Option<"tau", "tau", "double", "0.03",
           "Largest approximation error relative to the typical input size.">,
  ];
}

#endif  // LIB_TRANSFORMS_LINEARKERNEL_RELUNORMALIZATION_TD_
