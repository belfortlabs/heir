#include <algorithm>
#include <cstdint>
#include <optional>

#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/Kernel/IR/KernelOps.h"
#include "lib/Dialect/Mgmt/IR/MgmtAttributes.h"
#include "lib/Dialect/Mgmt/IR/MgmtOps.h"
#include "lib/Dialect/Mgmt/Transforms/AnnotateMgmt.h"
#include "lib/Dialect/Secret/IR/SecretOps.h"
#include "lib/Utils/AttributeUtils.h"
#include "lib/Utils/RotationUtils.h"
#include "llvm/include/llvm/ADT/DenseMap.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/EquivalenceClasses.h"   // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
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

// The linear transforms that start from one segment at one level with one
// set of diagonals. With keys prepared per level, transforms that agree in
// the last two share their rotation keys.
struct TransformGroup {
  Value segment;
  Attribute diagonals;
  int64_t level;
  int64_t count;
  // The number of rotation keys one such transform needs.
  int64_t rotations;
};

// The size of a plaintext diagonal and of a rotation key at each level, in
// limbs. A plaintext is counted with the limbs of its level and the auxiliary
// limbs, and a key as two such polynomials per key-switching digit.
struct LevelSizes {
  SmallVector<int64_t> limbs;
  int64_t aux = 1;

  int64_t plaintext(int64_t level) const { return limbsAt(level) + aux; }
  int64_t key(int64_t level) const {
    int64_t digits = (limbsAt(level) + aux - 1) / aux;
    return 2 * digits * (limbsAt(level) + aux);
  }

 private:
  int64_t limbsAt(int64_t level) const {
    if (level < 0) return 1;
    if (level < static_cast<int64_t>(limbs.size())) return limbs[level];
    return level + 1;
  }
};

LevelSizes levelSizes(cheddar::ParameterSetAttr parameterSet) {
  LevelSizes sizes;
  if (DenseI32ArrayAttr config = parameterSet.getLevelConfig()) {
    ArrayRef<int32_t> pairs = config.asArrayRef();
    for (size_t i = 0; i + 1 < pairs.size(); i += 2) {
      sizes.limbs.push_back(pairs[i] + pairs[i + 1]);
    }
  }
  if (auto aux = parameterSet.getDefaultNumAux()) {
    sizes.aux = *aux;
  } else if (DenseI64ArrayAttr primes = parameterSet.getAuxPrimes()) {
    sizes.aux = primes.size();
  }
  sizes.aux = std::max<int64_t>(sizes.aux, 1);
  return sizes;
}

// Chooses how far each segment drops, at most `slack`, so that the rotation
// keys and the plaintext diagonals of the linear transforms take the fewest
// limbs. A key is shared by the transforms with its diagonals at its level.
// The search moves one segment at a time to its best drop given the others
// until none changes. It runs once from the largest drops and once from no
// drop, since a group of segments that share a key set at either end cannot
// leave it one at a time, and returns the cheaper result.
llvm::DenseMap<Value, int64_t> alignTransforms(
    ArrayRef<TransformGroup> groups, const LevelSizes& sizes,
    const llvm::DenseMap<Value, int64_t>& slack) {
  SmallVector<Value> order;
  for (const TransformGroup& group : groups) {
    if (!llvm::is_contained(order, group.segment))
      order.push_back(group.segment);
  }
  auto cost = [&](const llvm::DenseMap<Value, int64_t>& drop) {
    int64_t limbs = 0;
    llvm::DenseSet<std::pair<Attribute, int64_t>> keys;
    for (const TransformGroup& group : groups) {
      int64_t level = group.level - drop.lookup(group.segment);
      int64_t diagonals =
          cast<DenseI64ArrayAttr>(group.diagonals).asArrayRef().size();
      limbs += group.count * diagonals * sizes.plaintext(level);
      if (keys.insert({group.diagonals, level}).second)
        limbs += group.rotations * sizes.key(level);
    }
    return limbs;
  };
  auto search = [&](llvm::DenseMap<Value, int64_t> drop) {
    for (int round = 0; round < 8; ++round) {
      bool changed = false;
      for (Value segment : order) {
        int64_t previous = drop[segment];
        int64_t best = previous;
        int64_t bestCost = cost(drop);
        for (int64_t candidate = slack.lookup(segment); candidate >= 0;
             --candidate) {
          drop[segment] = candidate;
          int64_t candidateCost = cost(drop);
          if (candidateCost < bestCost) {
            best = candidate;
            bestCost = candidateCost;
          }
        }
        drop[segment] = best;
        changed |= best != previous;
      }
      if (!changed) break;
    }
    return drop;
  };
  llvm::DenseMap<Value, int64_t> lowered = search(slack);
  llvm::DenseMap<Value, int64_t> none(slack);
  for (Value segment : order) none[segment] = 0;
  llvm::DenseMap<Value, int64_t> raised = search(none);
  return cost(raised) < cost(lowered) ? raised : lowered;
}

// Lowers the ciphertexts of one secret.generic body. Returns true if it
// changed the body. With `sizes`, rotation keys are per level, and a segment
// may stay above the level its use needs so that its linear transforms share
// keys with others.
bool lowerLevels(secret::GenericOp generic, const LevelSizes* sizes) {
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

  if (sizes) {
    SmallVector<TransformGroup> groups;
    for (Operation& op : *body) {
      auto transform = dyn_cast<kernel::LinearTransformOp>(op);
      if (!transform || !level.count(transform.getInput())) continue;
      Value segment = segments.getOrInsertLeaderValue(transform.getInput());
      Attribute diagonals = transform.getDiagonalIndicesAttr();
      int64_t transformLevel = level.lookup(transform.getInput());
      auto* group = llvm::find_if(groups, [&](const TransformGroup& g) {
        return g.segment == segment && g.diagonals == diagonals &&
               g.level == transformLevel;
      });
      if (group == groups.end()) {
        SmallVector<int32_t> shifts(transform.getDiagonalIndices());
        int64_t slots =
            cast<ShapedType>(transform.getDiagonals().getType()).getDimSize(1);
        int64_t rotations =
            lintransRotationIndices(shifts, slots, /*logBSGS=*/0).size();
        groups.push_back({segment, diagonals, transformLevel, 1, rotations});
      } else {
        ++group->count;
      }
    }
    lowest = alignTransforms(groups, *sizes, lowest);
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
    // Cyclops prepares a rotation key per level when the parameter set asks
    // for level-specific key switching.
    std::optional<LevelSizes> sizes;
    if (auto parameterSet =
            getOperation()->getAttrOfType<cheddar::ParameterSetAttr>(
                cheddar::kParameterSetAttrName)) {
      BoolAttr levelSpecific = parameterSet.getLevelSpecificKs();
      if (levelSpecific && levelSpecific.getValue())
        sizes = levelSizes(parameterSet);
    }
    bool changed = false;
    getOperation()->walk([&](secret::GenericOp generic) {
      changed |= lowerLevels(generic, sizes ? &*sizes : nullptr);
    });
    if (!changed) return;
    OpPassManager annotate("builtin.module");
    annotate.addPass(mgmt::createAnnotateMgmt());
    if (failed(runPipeline(annotate, getOperation()))) signalPassFailure();
  }
};

}  // namespace heir
}  // namespace mlir
