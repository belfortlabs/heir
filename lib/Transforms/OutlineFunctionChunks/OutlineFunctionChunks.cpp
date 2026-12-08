#include "lib/Transforms/OutlineFunctionChunks/OutlineFunctionChunks.h"

#include <string>
#include <utility>
#include <vector>

#include "llvm/include/llvm/ADT/DenseMap.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/MapVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SetVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinDialect.h"         // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"           // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"            // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project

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
  // An argument of `func` that a chunk receives keeps its attributes, which
  // later passes use to tell what the argument is.
  for (auto [index, input] : llvm::enumerate(inputs)) {
    auto argument = dyn_cast<BlockArgument>(input);
    if (!argument || argument.getOwner() != &func.getBody().front()) continue;
    if (DictionaryAttr attrs = func.getArgAttrDict(argument.getArgNumber())) {
      chunkFunc.setArgAttrs(index, attrs);
    }
  }
  // A chunk has one call site, so the inliner would otherwise undo the split.
  chunkFunc.setNoInline(true);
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

// Returns the operation of `block` that `op` is, or is nested in.
Operation* topLevelOp(Operation* op, Block& block) {
  while (op && op->getBlock() != &block) op = op->getParentOp();
  return op;
}

using Chunks = SmallVector<SmallVector<Operation*>>;

llvm::DenseMap<Operation*, size_t> chunkIndices(const Chunks& chunks) {
  llvm::DenseMap<Operation*, size_t> chunkOf;
  for (auto [index, chunk] : llvm::enumerate(chunks)) {
    for (Operation* op : chunk) chunkOf[op] = index;
  }
  return chunkOf;
}

// Moves every allocation of statically known size whose buffer is used
// outside the chunk of the allocation to the start of `block`, where it
// belongs to no chunk. The chunks that use the buffer receive it as an
// argument.
void hoistSharedAllocations(Block& block, Chunks& chunks) {
  llvm::DenseMap<Operation*, size_t> chunkOf = chunkIndices(chunks);
  llvm::DenseSet<Operation*> hoisted;
  for (auto& chunk : chunks) {
    for (Operation* op : chunk) {
      if (!isa<memref::AllocOp, memref::AllocaOp>(op) ||
          op->getNumOperands() != 0) {
        continue;
      }
      bool shared = llvm::any_of(op->getUsers(), [&](Operation* user) {
        auto it = chunkOf.find(topLevelOp(user, block));
        return it == chunkOf.end() || it->second != chunkOf[op];
      });
      if (shared) hoisted.insert(op);
    }
  }
  if (hoisted.empty()) return;

  SmallVector<Operation*> inOrder;
  for (auto& chunk : chunks) {
    for (Operation* op : chunk) {
      if (hoisted.contains(op)) inOrder.push_back(op);
    }
    llvm::erase_if(chunk, [&](Operation* op) { return hoisted.contains(op); });
  }
  Operation* first = nullptr;
  for (auto& chunk : chunks) {
    if (chunk.empty()) continue;
    first = chunk.front();
    break;
  }
  if (!first) return;
  for (Operation* op : inOrder) op->moveBefore(first);
}

// An operation that is repeated in each chunk that uses its result instead of
// being passed between chunks: a pure operation without operands, such as a
// constant, or a view of a buffer. A constant passed as an argument is no
// longer a constant in the chunk, and a chunk that uses a view takes the
// viewed buffer instead.
bool isRematerializable(Operation* op) {
  if (op->getNumRegions() != 0 || op->getNumResults() != 1 || !isPure(op)) {
    return false;
  }
  return op->getNumOperands() == 0 || isa<ViewLikeOpInterface>(op);
}

// Gives every chunk its own copy of the rematerializable operations it uses
// from another chunk. A chunk can grow past the size limit by these copies.
void rematerializeAcrossChunks(Block& block, Chunks& chunks) {
  llvm::DenseMap<Operation*, size_t> chunkOf = chunkIndices(chunks);

  SmallVector<Operation*> candidates;
  for (auto& chunk : chunks) {
    for (Operation* op : chunk) {
      if (isRematerializable(op)) candidates.push_back(op);
    }
  }

  // Last to first, so that the operands of a copy are in turn copied to its
  // chunk, and placed before it.
  for (Operation* op : llvm::reverse(candidates)) {
    llvm::MapVector<size_t, SmallVector<OpOperand*>> usesByChunk;
    for (OpOperand& use : op->getResult(0).getUses()) {
      auto it = chunkOf.find(topLevelOp(use.getOwner(), block));
      // The terminator belongs to no chunk and keeps using the original.
      if (it == chunkOf.end() || it->second == chunkOf[op]) continue;
      usesByChunk[it->second].push_back(&use);
    }
    for (auto& [index, uses] : usesByChunk) {
      Operation* copy = op->clone();
      block.getOperations().insert(Block::iterator(chunks[index].front()),
                                   copy);
      chunks[index].insert(chunks[index].begin(), copy);
      chunkOf[copy] = index;
      for (OpOperand* use : uses) use->set(copy->getResult(0));
    }
  }
}

// Returns, for each position `i`, whether `ops[i - 1]` and `ops[i]` must stay
// in one chunk: a value of a dialect type stays in one chunk with all its
// users, so that no chunk returns it.
std::vector<bool> dialectTypedValueCuts(Block& block,
                                        ArrayRef<Operation*> ops) {
  llvm::DenseMap<Operation*, size_t> position;
  for (auto [index, op] : llvm::enumerate(ops)) position[op] = index;

  std::vector<bool> forbidden(ops.size() + 1, false);
  for (auto [index, op] : llvm::enumerate(ops)) {
    for (Value result : op->getResults()) {
      if (isa<BuiltinDialect>(result.getType().getDialect())) continue;
      for (Operation* user : result.getUsers()) {
        auto it = position.find(topLevelOp(user, block));
        // The terminator is not in `ops`. A value it uses is returned by
        // whichever chunk defines it, so no cut after the definition helps.
        size_t last = it == position.end() ? ops.size() : it->second;
        for (size_t cut = index + 1; cut <= last; ++cut) forbidden[cut] = true;
      }
    }
  }
  return forbidden;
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

      // Position `i` is the cut between `ops[i - 1]` and `ops[i]`.
      std::vector<bool> forbidden(ops.size() + 1, false);
      if (onlyBuiltinResults) forbidden = dialectTypedValueCuts(block, ops);
      Chunks chunks;
      for (size_t start = 0; start < ops.size();) {
        size_t end = std::min<size_t>(start + maxOps, ops.size());
        while (end < ops.size() && forbidden[end]) ++end;
        chunks.emplace_back(ops.begin() + start, ops.begin() + end);
        start = end;
      }
      if (chunks.size() < 2) continue;

      if (hoistAllocations) hoistSharedAllocations(block, chunks);
      rematerializeAcrossChunks(block, chunks);

      unsigned index = 0;
      for (ArrayRef<Operation*> chunk : chunks) {
        if (chunk.empty()) continue;
        std::string name = (func.getName() + "__chunk" + Twine(index++)).str();
        outlineChunk(func, chunk, name);
      }
    }
  }
};

}  // namespace heir
}  // namespace mlir
