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
    range of a value. They are set on each linalg operation that takes the
    value as an operand, which is where the passes that approximate a function
    read the domain of its input. An operation with several annotated operands
    gets the smallest range that contains all of them, and one that already
    has a domain keeps it. All `mlir.user` attributes are removed.

    The pass has to run before any pass that replaces the annotated
    operations.

    (* example filepath=tests/Transforms/import_user_annotations/doctest.mlir *)
  }];
}

#endif  // LIB_TRANSFORMS_IMPORTUSERANNOTATIONS_IMPORTUSERANNOTATIONS_TD_
