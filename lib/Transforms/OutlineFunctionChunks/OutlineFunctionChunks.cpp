#include "lib/Transforms/OutlineFunctionChunks/OutlineFunctionChunks.h"

#include <string>

#include "llvm/include/llvm/ADT/DenseSet.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SetVector.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_OUTLINEFUNCTIONCHUNKS
#include "lib/Transforms/OutlineFunctionChunks/OutlineFunctionChunks.h.inc"

namespace {

// Moves `chunk`, a run of consecutive operations of `func`'s only block, into
// a new function inserted before `func`, and calls it in their place.
void outlineChunk(func::FuncOp func, ArrayRef<Operation*> chunk,
                  StringRef name) {
  llvm::DenseSet<Operation*> inChunk;
  for (Operation* op : chunk) {
    op->walk([&](Operation* nested) { inChunk.insert(nested); });
  }

  // A value defined inside a region of a chunk operation is local to that
  // operation, so only the top-level operations define candidate outputs,
  // while every nested operand is a candidate input.
  auto definedInChunk = [&](Value value) {
    if (Operation* def = value.getDefiningOp()) return inChunk.contains(def);
    Operation* owner = cast<BlockArgument>(value).getOwner()->getParentOp();
    return inChunk.contains(owner);
  };

  llvm::SetVector<Value> inputs;
  for (Operation* op : chunk) {
    op->walk([&](Operation* nested) {
      for (Value operand : nested->getOperands()) {
        if (!definedInChunk(operand)) inputs.insert(operand);
      }
    });
  }

  SmallVector<Value> outputs;
  for (Operation* op : chunk) {
    for (Value result : op->getResults()) {
      bool usedOutside = llvm::any_of(result.getUsers(), [&](Operation* user) {
        return !inChunk.contains(user);
      });
      if (usedOutside) outputs.push_back(result);
    }
  }

  SmallVector<Type> inputTypes, outputTypes;
  for (Value input : inputs) inputTypes.push_back(input.getType());
  for (Value output : outputs) outputTypes.push_back(output.getType());

  OpBuilder builder(func);
  Location loc = chunk.front()->getLoc();
  func::FuncOp chunkFunc = func::FuncOp::create(
      builder, loc, name, builder.getFunctionType(inputTypes, outputTypes));
  chunkFunc.setPrivate();
  Block* body = chunkFunc.addEntryBlock();

  builder.setInsertionPoint(chunk.front());
  func::CallOp call =
      func::CallOp::create(builder, loc, chunkFunc, inputs.getArrayRef());
  for (auto [output, replacement] : llvm::zip(outputs, call.getResults())) {
    output.replaceUsesWithIf(replacement, [&](OpOperand& use) {
      return !inChunk.contains(use.getOwner());
    });
  }

  for (Operation* op : chunk) op->moveBefore(body, body->end());
  for (auto [input, argument] : llvm::zip(inputs, body->getArguments())) {
    Value(input).replaceUsesWithIf(argument, [&](OpOperand& use) {
      return inChunk.contains(use.getOwner());
    });
  }
  builder.setInsertionPointToEnd(body);
  func::ReturnOp::create(builder, loc, outputs);
}

}  // namespace

struct OutlineFunctionChunks
    : impl::OutlineFunctionChunksBase<OutlineFunctionChunks> {
  using OutlineFunctionChunksBase::OutlineFunctionChunksBase;

  void runOnOperation() override {
    if (maxOps == 0) return;
    ModuleOp module = getOperation();
    SmallVector<func::FuncOp> funcs(module.getOps<func::FuncOp>());
    for (func::FuncOp func : funcs) {
      if (func.isExternal() || !llvm::hasSingleElement(func.getBody())) {
        continue;
      }
      Block& block = func.getBody().front();
      SmallVector<Operation*> ops;
      for (Operation& op : block.without_terminator()) ops.push_back(&op);
      if (ops.size() <= maxOps) continue;

      unsigned index = 0;
      for (size_t start = 0; start < ops.size(); start += maxOps) {
        size_t size = std::min<size_t>(maxOps, ops.size() - start);
        std::string name = (func.getName() + "__chunk" + Twine(index++)).str();
        outlineChunk(func, ArrayRef<Operation*>(ops).slice(start, size), name);
      }
    }
  }
};

}  // namespace heir
}  // namespace mlir
