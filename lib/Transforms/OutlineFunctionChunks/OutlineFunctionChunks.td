#ifndef LIB_TRANSFORMS_OUTLINEFUNCTIONCHUNKS_OUTLINEFUNCTIONCHUNKS_TD_
#define LIB_TRANSFORMS_OUTLINEFUNCTIONCHUNKS_OUTLINEFUNCTIONCHUNKS_TD_

include "mlir/Pass/PassBase.td"

def OutlineFunctionChunks : Pass<"outline-function-chunks", "ModuleOp"> {
  let summary = "Split large straight-line functions into chunk functions";
  let description = [{
  Splits the body of each single-block function with more than `max-ops`
  top-level operations into consecutive chunks of at most `max-ops` operations.
  Each chunk moves to a new private function `<name>__chunk<i>`, whose
  arguments are the values the chunk uses from outside it and whose results
  are the values it defines that are used after it. The original function
  keeps one call per chunk.

  Target compilers can reject or take very long on a single function with
  hundreds of thousands of statements, which a fully unrolled FHE program
  easily reaches. The Go compiler, for example, fails with an internal error
  in its liveness analysis.
  }];

  let dependentDialects = ["mlir::func::FuncDialect"];

  let options = [
    Option<"maxOps", "max-ops", "unsigned", /*default=*/"2000",
           "Largest number of top-level operations in one function.">,
  ];
}

#endif  // LIB_TRANSFORMS_OUTLINEFUNCTIONCHUNKS_OUTLINEFUNCTIONCHUNKS_TD_
