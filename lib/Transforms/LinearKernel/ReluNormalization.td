#ifndef LIB_TRANSFORMS_LINEARKERNEL_RELUNORMALIZATION_TD_
#define LIB_TRANSFORMS_LINEARKERNEL_RELUNORMALIZATION_TD_

include "mlir/Pass/PassBase.td"

def ReluNormalization : Pass<"relu-normalization", "ModuleOp"> {
  let summary = "Scale ReLU inputs to [-1, 1] and choose an approximation per ReLU";
  let description = [{
  Rewrites each ReLU `arith.maximumf %x, 0` on a tensor that carries
  calibration statistics to `s * max(x * (1 / s), 0)`, and chooses how the
  ReLU on [-1, 1] is approximated. A ReLU without statistics is left alone.

  The statistics are attributes written by the front end from the values the
  ReLU input took on calibration inputs:

  - `calib_channel_dim`: the dimension of the tensor that indexes channels,
    or -1 if the statistics describe the whole tensor.
  - `calib_channel_min`, `calib_channel_max`: the minimum and maximum of the
    input per channel.
  - `calib_abs_mean`: the mean of the absolute value of the input per channel.

  The bound `s` of a channel is `margin * max(|min|, |max|)`, per channel or
  for the whole tensor. The approximation is the cheapest of a single
  polynomial of degree 5, 15, 31 or 63 and the composite-sign method whose
  worst-case error on [-1, 1] is at most `tau * r`, where `r` is the median
  over channels of `mean |x| / s`: the error of the approximation relative to
  the typical size of an input.

  The new ReLU gets the domain [-1, 1] and the attributes `degree` and
  `relu_method` that `polynomial-approximation` reads. The two scale
  multiplications are constants along the channel dimension, which
  `linalg-fuse-linear-ops` folds into neighbouring linear operations.
  }];
  let dependentDialects = ["mlir::arith::ArithDialect"];
  let options = [
    Option<"mode", "mode", "std::string", "\"per-channel\"",
           "per-channel or per-tensor bounds.">,
    Option<"margin", "margin", "double", "1.25",
           "Factor applied to the calibrated bound.">,
    Option<"rung", "rung", "std::string", "\"auto\"",
           "auto, deg5, deg15, deg31, deg63 or composite.">,
    Option<"tau", "tau", "double", "0.1",
           "Largest approximation error relative to the typical input size.">,
  ];
}

#endif  // LIB_TRANSFORMS_LINEARKERNEL_RELUNORMALIZATION_TD_
