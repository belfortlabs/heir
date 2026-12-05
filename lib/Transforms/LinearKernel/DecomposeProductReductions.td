#ifndef LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSEPRODUCTREDUCTIONS_TD_
#define LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSEPRODUCTREDUCTIONS_TD_

include "mlir/Pass/PassBase.td"

def DecomposeProductReductions : Pass<"decompose-product-reductions"> {
  let summary = "Rewrite product reductions as slices and elementwise products";
  let description = [{
  Rewrites a `linalg.reduce` with static shapes whose combiner is a
  multiplication into operations that the linear kernel handles:

  - One `tensor.extract_slice` per index of the reduced dimensions. Each
    slice is linear in the input.
  - A balanced tree of elementwise products over the slices, so that a
    reduction over `n` indices has multiplicative depth `ceil(log2(n))`.

  The result is multiplied with the initial value unless that is a constant
  one.

  (* example filepath=tests/Transforms/decompose_product_reductions/doctest.mlir *)
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect",
  ];
}

#endif  // LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSEPRODUCTREDUCTIONS_TD_
