#include "lib/Dialect/Cheddar/Transforms/FoldBootstrapTargetLevel.h"

#include <cstdint>

#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CKKS/IR/CKKSOps.h"
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/LWE/IR/LWEOps.h"
#include "llvm/include/llvm/ADT/STLExtras.h"         // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"           // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"         // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"          // from @llvm-project

namespace mlir::heir::cheddar {

#define GEN_PASS_DEF_CHEDDARFOLDBOOTSTRAPTARGETLEVEL
#include "lib/Dialect/Cheddar/Transforms/FoldBootstrapTargetLevel.h.inc"

namespace {

int64_t levelOf(Value value) {
  return lwe::getCtTy(value).getModulusChain().getCurrent();
}

struct FoldBootstrapTargetLevel
    : impl::CheddarFoldBootstrapTargetLevelBase<FoldBootstrapTargetLevel> {
  using CheddarFoldBootstrapTargetLevelBase::
      CheddarFoldBootstrapTargetLevelBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto family =
        module->getAttrOfType<ParameterFamilyAttr>(kParameterFamilyAttrName);
    if (!family) return;
    if (logMessageRatio >= 0) {
      auto config =
          module->getAttrOfType<BootstrapConfigAttr>(kBootstrapConfigAttrName);
      if (!config || logMessageRatio != config.getLogMessageRatio().value_or(
                                            kCyclopsDefaultLogMessageRatio))
        return;
    }
    ArrayRef<int64_t> outputLevels = family.getOutputLevels().asArrayRef();

    SmallVector<ckks::LevelReduceOp> reductions;
    module.walk([&](ckks::LevelReduceOp reduce) {
      auto bootstrap = reduce.getInput().getDefiningOp<ckks::BootstrapOp>();
      if (!bootstrap || bootstrap.getTargetLevel() ||
          !bootstrap.getOutput().hasOneUse())
        return;
      int64_t level = levelOf(reduce.getOutput());
      if (level < levelOf(bootstrap.getOutput()) &&
          llvm::is_contained(outputLevels, level))
        reductions.push_back(reduce);
    });

    for (ckks::LevelReduceOp reduce : reductions) {
      auto bootstrap = reduce.getInput().getDefiningOp<ckks::BootstrapOp>();
      // At the bootstrap, not the reduction: a reduction inside a loop would
      // otherwise pull the bootstrap into every iteration.
      OpBuilder builder(bootstrap);
      auto folded = ckks::BootstrapOp::create(
          builder, bootstrap.getLoc(), reduce.getOutput().getType(),
          bootstrap.getInput(),
          builder.getI64IntegerAttr(levelOf(reduce.getOutput())));
      reduce.getOutput().replaceAllUsesWith(folded.getOutput());
      reduce.erase();
      bootstrap.erase();
    }
  }
};

}  // namespace
}  // namespace mlir::heir::cheddar
