#ifndef LIB_TRANSFORMS_OUTLINEFUNCTIONCHUNKS_OUTLINEFUNCTIONCHUNKS_H_
#define LIB_TRANSFORMS_OUTLINEFUNCTIONCHUNKS_OUTLINEFUNCTIONCHUNKS_H_

#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/Pass/Pass.h"                // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DECL
#include "lib/Transforms/OutlineFunctionChunks/OutlineFunctionChunks.h.inc"

#define GEN_PASS_REGISTRATION
#include "lib/Transforms/OutlineFunctionChunks/OutlineFunctionChunks.h.inc"

}  // namespace heir
}  // namespace mlir

#endif  // LIB_TRANSFORMS_OUTLINEFUNCTIONCHUNKS_OUTLINEFUNCTIONCHUNKS_H_
