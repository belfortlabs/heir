#include <algorithm>
#include <cstdint>

#include "lib/Dialect/Mgmt/IR/MgmtAttributes.h"
#include "lib/Dialect/Mgmt/IR/MgmtOps.h"
#include "lib/Dialect/Mgmt/Transforms/AnnotateMgmt.h"
#include "lib/Dialect/Secret/IR/SecretOps.h"
#include "lib/Utils/AttributeUtils.h"
#include "llvm/include/llvm/ADT/DenseMap.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/EquivalenceClasses.h"   // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/Pass/PassManager.h"         // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project

// IWYU pragma: begin_keep
#include "lib/Transforms/SecretInsertMgmt/Passes.h"
#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project
// IWYU pragma: end_keep

#define DEBUG_TYPE "lower-levels-after-bootstrap"

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_LOWERLEVELSAFTERBOOTSTRAP
#include "lib/Transforms/SecretInsertMgmt/Passes.h.inc"

namespace {

// Lowers the ciphertexts of one secret.generic body. Returns true if it
// changed the body.
bool lowerLevels(secret::GenericOp generic) {
  Block* body = generic.getBody();
  bool hasBootstrap = false;
  for (Operation& op : *body) {
    // Levels inside a region or across a call are not tracked here.
    if (op.getNumRegions() > 0 || isa<func::CallOp>(op)) return false;
    hasBootstrap |= isa<mgmt::BootstrapOp>(op);
  }
  // Without a bootstrap the chain is as deep as the program, and nothing sits
  // higher than it has to.
  if (!hasBootstrap) return false;

  // The ciphertexts of the body: its arguments and everything computed from
  // them.
  llvm::DenseMap<Value, int64_t> level;
  auto track = [&](Value value) {
    mgmt::MgmtAttr attr = mgmt::findMgmtAttrAssociatedWith(value);
    if (!attr) return false;
    level[value] = attr.getLevel();
    return true;
  };
  SmallVector<Value> sources;
  for (BlockArgument argument : body->getArguments()) {
    if (track(argument)) sources.push_back(argument);
  }

  // Ciphertexts joined by an operation move together: lowering one operand
  // of an addition means lowering the other. A bootstrap separates its
  // operand from its result.
  llvm::EquivalenceClasses<Value> segments;
  for (Operation& op : *body) {
    SmallVector<Value> ciphertexts;
    for (Value operand : op.getOperands()) {
      if (level.count(operand)) ciphertexts.push_back(operand);
    }
    if (ciphertexts.empty()) continue;
    bool isBootstrap = isa<mgmt::BootstrapOp>(op);
    for (Value result : op.getResults()) {
      if (!track(result)) return false;
      if (isBootstrap) {
        sources.push_back(result);
        segments.insert(result);
      } else {
        ciphertexts.push_back(result);
      }
    }
    for (Value ciphertext : ciphertexts) {
      segments.unionSets(ciphertexts.front(), ciphertext);
    }
  }

  // The lowest level each segment reaches is how far all of it can drop.
  llvm::DenseMap<Value, int64_t> lowest;
  for (auto [value, valueLevel] : level) {
    Value leader = segments.getOrInsertLeaderValue(value);
    auto [it, inserted] = lowest.try_emplace(leader, valueLevel);
    if (!inserted) it->second = std::min(it->second, valueLevel);
  }

  bool changed = false;
  for (Value source : sources) {
    int64_t drop = lowest.lookup(segments.getOrInsertLeaderValue(source));
    if (drop <= 0) continue;
    OpBuilder builder(body, body->begin());
    if (Operation* definition = source.getDefiningOp()) {
      builder.setInsertionPointAfter(definition);
    }
    auto lowered =
        mgmt::LevelReduceOp::create(builder, source.getLoc(), source, drop);
    source.replaceAllUsesExcept(lowered.getOutput(), lowered);
    changed = true;
  }
  return changed;
}

}  // namespace

struct LowerLevelsAfterBootstrap
    : impl::LowerLevelsAfterBootstrapBase<LowerLevelsAfterBootstrap> {
  using LowerLevelsAfterBootstrapBase::LowerLevelsAfterBootstrapBase;

  void runOnOperation() override {
    bool changed = false;
    getOperation()->walk(
        [&](secret::GenericOp generic) { changed |= lowerLevels(generic); });
    if (!changed) return;
    OpPassManager annotate("builtin.module");
    annotate.addPass(mgmt::createAnnotateMgmt());
    if (failed(runPipeline(annotate, getOperation()))) signalPassFailure();
  }
};

}  // namespace heir
}  // namespace mlir
