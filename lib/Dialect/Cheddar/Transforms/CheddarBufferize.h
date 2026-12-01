#ifndef LIB_DIALECT_CHEDDAR_TRANSFORMS_CHEDDARBUFFERIZE_H_
#define LIB_DIALECT_CHEDDAR_TRANSFORMS_CHEDDARBUFFERIZE_H_

#include <memory>

#include "mlir/include/mlir/Pass/Pass.h"         // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

// Bufferizes a cheddar module with the upstream One-Shot pipeline and turns
// every buffer result into a caller-provided out-param (`bufferize.result`).
void buildCheddarBufferizationPipeline(OpPassManager& pm);

// Moves each unconditional `bufferization.dealloc` of a buffer allocated in the
// same block to just after the last use of that buffer. Runs between upstream's
// deallocation simplification and deallocation lowering.
std::unique_ptr<Pass> createDeallocateAtLastUsePass();

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_CHEDDAR_TRANSFORMS_CHEDDARBUFFERIZE_H_
