#ifndef LIB_DIALECT_SECRET_IR_SECRETATTRIBUTES_TD_
#define LIB_DIALECT_SECRET_IR_SECRETATTRIBUTES_TD_

include "lib/Dialect/Secret/IR/SecretDialect.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/OpAsmInterface.td"

class Secret_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<Secret_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
  let assemblyFormat = "`<` struct(params) `>`";
  let genMnemonicAlias = 1;
}

def Secret_KernelAttr : Secret_Attr<"Kernel", "kernel"> {
  let summary = "An annotation describing an implementation kernel for a given op.";
  let description = [{
    This attribute is used for two purposes:

    1. To allow the input IR to annotate fixed kernels on ops that the rest of the
    compiler must respect.
    2. To allow the layout optimization pipeline to materialize its kernel selection
    decisions to the IR.

    The `name` field corresponds to an internally-defined kernel name, and if
    `force` is set to `true`, then the kernel may not be overridden by HEIR's
    internal passes.

    The optional `secretOperand` field is the index of the secret operand, for
    kernels that need to know which of their operands is secret (e.g.,
    `MatmulDiagonal`). The secretness analysis is not available when the kernel
    is lowered, so the kernel selection records it here.
  }];
  let parameters = (ins
    "::mlir::heir::KernelName":$name,
    "bool":$force,
    OptionalParameter<"std::optional<int64_t>">:$secretOperand
  );
  let builders = [
    AttrBuilder<(ins
      "::mlir::heir::KernelName":$name,
      "bool":$force,
      CArg<"std::optional<int64_t>", "std::nullopt">:$secretOperand), [{
      return $_get($_ctxt, name, force, secretOperand);
    }]>
  ];
  let skipDefaultBuilders = 1;
}

#endif  // LIB_DIALECT_SECRET_IR_SECRETATTRIBUTES_TD_
