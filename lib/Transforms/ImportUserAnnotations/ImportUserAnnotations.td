#ifndef LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_TD_
#define LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_TD_

include "mlir/Pass/PassBase.td"

def ImportUserAnnotations : Pass<"import-user-annotations", "ModuleOp"> {
  let summary = "Converts torch-mlir's `mlir.user` annotations to the attributes HEIR reads";
  let description = [{
    torch-mlir exports the metadata a user attaches to a value as an
    `mlir.user` attribute: a dictionary on a function argument, and on an
    operation an array with one dictionary per result.

    This pass moves the entries of an argument's dictionary to attributes of
    the argument, so that `{mlir.user = {secret.secret}}` becomes
    `{secret.secret}`. The entries `domain_lower` and `domain_upper` give the
    range of a value. All `mlir.user` attributes are removed.

    The passes that approximate a function read the domain of its input from
    the operation, so this pass sets `domain_lower` and `domain_upper` on the
    operations that read a value with a known range. In the body of a
    `linalg.generic`, each operation that is approximated gets the range of
    its own operand: a unary function that of its operand, a maximum, minimum
    or power with a constant that of the other operand, a division that of
    the divisor, and a comparison that of the difference of its operands.
    Any other linalg operation gets the smallest range that contains those of
    its operands. An operation that already has a domain keeps it, and the
    domain of a linalg operation that reads one tensor is taken as the range
    of that tensor. Such a domain is restricted to the bounds that hold for
    the tensor on every input, which follow through the operations that FHE
    evaluates exactly: a sum of squares is never negative, whatever range
    the calibration gave it.

    torch-mlir lowers one operation of the model to several, and only the
    values of the model can be annotated. The ranges of the values in between
    follow by interval arithmetic: through the scalar operations of a linalg
    body, through a maximum, minimum or sum over a dimension, and through the
    operations that pad, reshape, slice or concatenate a tensor. An annotation
    takes precedence over a range derived this way.

    No range follows through a convolution or a matrix multiplication. The
    bound that holds for every input is the sum of the magnitudes of the
    weights times the bound of the input, which is far above the values a
    model produces, and a domain that wide costs the approximation its
    precision. The result of such an operation needs an annotation if an
    approximated operation reads it.

    The pass has to run before any pass that replaces the annotated
    operations.

    (* example filepath=tests/Transforms/import_user_annotations/doctest.mlir *)
  }];
}

#endif  // LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_TD_
