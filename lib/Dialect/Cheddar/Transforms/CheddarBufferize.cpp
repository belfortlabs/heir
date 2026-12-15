#include "lib/Dialect/Cheddar/Transforms/CheddarBufferize.h"

#include <memory>

#include "llvm/include/llvm/ADT/DenseSet.h"        // from @llvm-project
#include "llvm/include/llvm/ADT/SCCIterator.h"     // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"     // from @llvm-project
#include "mlir/include/mlir/Analysis/CallGraph.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/Bufferization.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/Transforms/Passes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/Transforms/Passes.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project
#include "mlir/include/mlir/Pass/Pass.h"                 // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"          // from @llvm-project
#include "mlir/include/mlir/Transforms/Passes.h"         // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

namespace {

// CSE can share an empty tensor between independent users: the destinations of
// destination-style operations and the initial values of loop-carried tensors.
// Give each use its own undefined tensor before empty-tensor elimination
// threads that destination back to its producer. Otherwise One-Shot must copy
// the produced payloads to preserve the separate tensor results, and its
// analysis time grows faster than quadratically in the number of users that
// share one tensor.
struct SeparateEmptyDestinations
    : PassWrapper<SeparateEmptyDestinations, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SeparateEmptyDestinations)

  StringRef getArgument() const final {
    return "cheddar-separate-empty-destinations";
  }

  void runOnOperation() override {
    SmallVector<tensor::EmptyOp> shared;
    getOperation().walk([&](tensor::EmptyOp empty) {
      if (!empty->hasOneUse() && !empty->use_empty()) shared.push_back(empty);
    });
    for (tensor::EmptyOp empty : shared) {
      SmallVector<OpOperand*> uses;
      for (OpOperand& use : empty->getUses()) uses.push_back(&use);
      // The first use keeps the original.
      for (OpOperand* use : ArrayRef<OpOperand*>(uses).drop_front()) {
        OpBuilder builder(use->getOwner());
        auto separate = cast<tensor::EmptyOp>(builder.clone(*empty));
        use->set(separate.getResult());
      }
    }
  }
};

// Convert callees before their callers, so allocations introduced at call sites
// are visible to upstream's return-allocation hoisting. Converting the whole
// module at once would first replace every return with a copy, then introduce
// the call-site allocations too late to hoist them into the caller's
// out-params.
struct PromoteBufferResults
    : PassWrapper<PromoteBufferResults, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PromoteBufferResults)

  StringRef getArgument() const final {
    return "cheddar-promote-buffer-results";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    const CallGraph callGraph(module);
    SmallVector<func::FuncOp> functions;
    // Collect the callee-first order before rewriting calls changes the graph.
    for (auto it = llvm::scc_begin(&callGraph); !it.isAtEnd(); ++it) {
      for (CallGraphNode* node : *it) {
        if (node->isExternal()) continue;
        auto function =
            dyn_cast<func::FuncOp>(node->getCallableRegion()->getParentOp());
        if (function && function->getParentOp() == module)
          functions.push_back(function);
      }
    }

    bufferization::BufferResultsToOutParamsOpts options;
    options.hoistStaticAllocs = true;
    options.addResultAttribute = true;
    options.modifyPublicFunctions = true;
    for (func::FuncOp function : functions) {
      options.filterFn = [function](func::FuncOp* candidate) {
        return *candidate == function;
      };
      if (failed(bufferization::promoteBufferResultsToOutParams(module,
                                                                options))) {
        signalPassFailure();
        return;
      }
    }
  }
};

// Returns false if the buffer can outlive its last use in `block`, in which
// case the deallocation must stay where it is. Otherwise sets `last` to the
// last operation of `block` that uses the buffer or a value that refers to it.
bool findLastUse(Value buffer, Operation* deallocation, Block* block,
                 Operation*& last) {
  SmallVector<Value> worklist = {buffer};
  llvm::DenseSet<Value> aliases = {buffer};
  auto addAlias = [&](Value value) {
    if (aliases.insert(value).second) worklist.push_back(value);
  };
  while (!worklist.empty()) {
    Value alias = worklist.pop_back_val();
    for (OpOperand& use : alias.getUses()) {
      Operation* user = use.getOwner();
      if (user == deallocation) continue;
      // A terminator hands the buffer to another block or to the caller, and a
      // store keeps a reference to it in another buffer.
      if (user->hasTrait<OpTrait::IsTerminator>()) return false;
      if (auto store = dyn_cast<memref::StoreOp>(user);
          store && store.getValueToStore() == alias)
        return false;
      // Views and casts of the buffer refer to its storage. So does an element
      // that is not a plain number, such as a ciphertext loaded from it.
      for (Value result : user->getResults()) {
        Type type = result.getType();
        if (isa<BaseMemRefType>(type) ||
            (isa<memref::LoadOp>(user) && !type.isIntOrIndexOrFloat()))
          addAlias(result);
      }
      Operation* ancestor = user;
      while (ancestor && ancestor->getBlock() != block)
        ancestor = ancestor->getParentOp();
      if (!ancestor) return false;
      if (last->isBeforeInBlock(ancestor)) last = ancestor;
    }
  }
  return true;
}

// Upstream's ownership-based deallocation releases a buffer at the end of the
// block that allocates it. A lowered network is one long block, so every
// intermediate ciphertext would stay on the device until evaluation returns.
// Move each unconditional deallocation of a locally allocated buffer to just
// after the last use of that buffer.
struct DeallocateAtLastUse
    : PassWrapper<DeallocateAtLastUse, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DeallocateAtLastUse)

  StringRef getArgument() const final {
    return "cheddar-deallocate-at-last-use";
  }

  StringRef getDescription() const final {
    return "Move unconditional deallocations to the last use of their buffer";
  }

  void runOnOperation() override {
    SmallVector<bufferization::DeallocOp> deallocations;
    getOperation().walk([&](bufferization::DeallocOp deallocation) {
      deallocations.push_back(deallocation);
    });
    for (bufferization::DeallocOp deallocation : deallocations) {
      if (deallocation.getMemrefs().size() != 1 ||
          !deallocation.getRetained().empty())
        continue;
      Value condition = deallocation.getConditions().front();
      if (!matchPattern(condition, m_One())) continue;
      Value buffer = deallocation.getMemrefs().front();
      Block* block = deallocation->getBlock();
      auto allocation = buffer.getDefiningOp<memref::AllocOp>();
      if (!allocation || allocation->getBlock() != block) continue;

      Operation* last = allocation;
      if (!findLastUse(buffer, deallocation, block, last)) continue;
      Operation* conditionOp = condition.getDefiningOp();
      if (conditionOp->getBlock() == block &&
          last->isBeforeInBlock(conditionOp))
        last = conditionOp;
      if (last->getNextNode() != deallocation.getOperation())
        deallocation->moveAfter(last);
    }
  }
};

}  // namespace

std::unique_ptr<Pass> createDeallocateAtLastUsePass() {
  return std::make_unique<DeallocateAtLastUse>();
}

void buildCheddarBufferizationPipeline(OpPassManager& pm) {
  pm.addPass(std::make_unique<SeparateEmptyDestinations>());
  pm.addPass(bufferization::createEmptyTensorEliminationPass());
  bufferization::OneShotBufferizePassOptions oneShot;
  oneShot.bufferizeFunctionBoundaries = true;
  oneShot.functionBoundaryTypeConversion =
      bufferization::LayoutMapOption::IdentityLayoutMap;
  pm.addPass(bufferization::createOneShotBufferizePass(oneShot));
  pm.addPass(memref::createFoldMemRefAliasOpsPass());
  pm.addPass(createCSEPass());
  pm.addPass(createCanonicalizerPass());
  bufferization::DropEquivalentBufferResultsPassOptions dropEquivalent;
  dropEquivalent.modifyPublicFunctions = true;
  pm.addPass(
      bufferization::createDropEquivalentBufferResultsPass(dropEquivalent));
  pm.addPass(std::make_unique<PromoteBufferResults>());
  pm.addPass(createCanonicalizerPass());
}

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir
