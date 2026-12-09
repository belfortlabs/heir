#ifndef LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSESECRETMATMUL_TD_
#define LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSESECRETMATMUL_TD_

include "mlir/Pass/PassBase.td"

def DecomposeSecretMatmul : Pass<"decompose-secret-matmul"> {
  let summary = "Rewrite a product of two secret matrices as broadcasts, an elementwise product and a sum";
  let description = [{
  Rewrites `linalg.matmul` and `linalg.batch_matmul` with static shapes whose
  two inputs are both secret into operations that the linear kernel and the
  slotwise operations handle. With loops `(i, k, j)` for `C[i, k] += A[i, j]
  * B[j, k]`:

  - `A` is broadcast along `k` and `B` along `i`, each to a tensor over all
    loops. A broadcast is linear in its input.
  - The two tensors are multiplied element by element. This is the only
    multiplication of two secret values, so the product has multiplicative
    depth one.
  - The product is summed over `j` into the initial value. The sum is linear
    in the product.

  The tensor over all loops has as many elements as the product has scalar
  multiplications.

  A product with a cleartext input is not rewritten: it is linear in its
  secret input and is evaluated as one linear transform.

  (* example filepath=tests/Transforms/decompose_secret_matmul/doctest.mlir *)
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::tensor::TensorDialect",
  ];
}

#endif  // LIB_TRANSFORMS_LINEARKERNEL_DECOMPOSESECRETMATMUL_TD_
