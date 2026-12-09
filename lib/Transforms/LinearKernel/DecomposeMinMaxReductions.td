#ifndef LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSEMINMAXREDUCTIONS_TD_
#define LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSEMINMAXREDUCTIONS_TD_

include "mlir/Pass/PassBase.td"

def DecomposeMinMaxReductions : Pass<"decompose-min-max-reductions"> {
  let summary = "Rewrite maximum and minimum reductions as slices and elementwise extrema";
  let description = [{
  Rewrites a reduction with static shapes whose combiner is a floating-point
  maximum or minimum into operations that the linear kernel and the
  polynomial approximation handle:

  - One `tensor.extract_slice` per index of the reduced dimensions. Each
    slice is linear in the input.
  - A balanced tree of extrema over the slices, where `max(a, b)` is written
    `b + max(a - b, 0)` and `min(a, b)` is written `a - max(a - b, 0)`, so
    that each extremum is a ReLU.

  The reduction is a `linalg.reduce`, or a `linalg.generic` in the form torch
  exports for `max(dim)` and `min(dim)`, which has a second result for the
  index of the extremum. The generic is rewritten only if that index is not
  used.

  The result is combined with the initial value unless that is the identity
  of the extremum.

  `domain_lower` and `domain_upper` attributes of the reduction, or of the
  maximum or minimum in its body, describe the range of its input. The ReLUs get the range of a difference of two such
  values. A `degree` attribute of the reduction is the degree of the
  approximation of each ReLU.

  (* example filepath=tests/Transforms/decompose_min_max_reductions/doctest.mlir *)
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
  ];
}

#endif  // LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSEMINMAXREDUCTIONS_TD_
