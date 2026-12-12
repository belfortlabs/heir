#include "lib/Transforms/SecretInsertMgmt/Pipeline.h"

// IWYU pragma: begin_keep
#include "lib/Dialect/Secret/IR/SecretDialect.h"
#include "lib/Transforms/SecretInsertMgmt/Passes.h"
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"       // from @llvm-project
#include "mlir/include/mlir/Pass/Pass.h"           // from @llvm-project
// IWYU pragma: end_keep

#include "lib/Dialect/Mgmt/IR/MgmtOps.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtOps.h"
#include "lib/Transforms/LinearKernel/LinearOp.h"
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_EARLYBOOTSTRAPPLACEMENT
#include "lib/Transforms/SecretInsertMgmt/Passes.h.inc"

// Whether `op` only renames the elements of its first operand or surrounds
// them with a constant: a reshape, or a pad with a constant value.
static bool isShapeOnly(Operation* op) {
  if (isa_and_nonnull<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(op)) {
    return true;
  }
  auto pad = dyn_cast_or_null<tensor::PadOp>(op);
  if (!pad) return false;
  Value padValue = pad.getConstantPaddingValue();
  return padValue && matchPattern(padValue, m_Constant());
}

// Rewrites bootstrap(reshape(pad(x))) to reshape(pad(bootstrap(x))).
//
// At this point the program still computes on tensors, and a pad or a reshape
// of a secret tensor is not an operation on ciphertexts yet: the layout
// passes may fold it into the operation that reads it, which they can only do
// while that operation reads it directly. The waterline analysis sees such
// operations as level-neutral and so may ask for the bootstrap on either side
// of them. Bootstrapping the tensor they are computed from is equivalent, and
// keeps them next to their reader.
static void moveBootstrapsAboveShapeOps(Operation* top) {
  SmallVector<mgmt::BootstrapOp> bootstraps;
  top->walk([&](mgmt::BootstrapOp op) { bootstraps.push_back(op); });
  for (mgmt::BootstrapOp bootstrap : bootstraps) {
    // The shape operations between the bootstrap and the tensor they are
    // computed from, nearest to the bootstrap first.
    SmallVector<Operation*> chain;
    Value source = bootstrap.getInput();
    while (isShapeOnly(source.getDefiningOp())) {
      chain.push_back(source.getDefiningOp());
      source = chain.back()->getOperand(0);
    }
    if (chain.empty()) continue;

    OpBuilder builder(bootstrap);
    Value cursor = mgmt::BootstrapOp::create(builder, bootstrap.getLoc(),
                                             source.getType(), source)
                       .getResult();
    // Other readers keep the tensor that was not bootstrapped, so the shape
    // operations are copied rather than moved.
    for (Operation* op : llvm::reverse(chain)) {
      Operation* copy = builder.clone(*op);
      copy->setOperand(0, cursor);
      cursor = copy->getResult(0);
    }
    bootstrap.getResult().replaceAllUsesWith(cursor);
    bootstrap.erase();
    for (Operation* op : chain) {
      if (!op->use_empty()) break;
      op->erase();
    }
  }
}

struct EarlyBootstrapPlacement
    : impl::EarlyBootstrapPlacementBase<EarlyBootstrapPlacement> {
  using EarlyBootstrapPlacementBase::EarlyBootstrapPlacementBase;

  void runOnOperation() override {
    if (!moduleIsCKKS(getOperation())) {
      return;
    }
    int budget = levelBudget;
    int absoluteWaterline = budget - bootstrapWaterline;
    int idCounter = 0;
    // What costs a level once the program is lowered: a multiplication with a
    // secret operand, and everything that becomes a linear transform.
    auto reducesLevel = [](Operation* op) {
      return isa<arith::MulFOp, arith::MulIOp, tensor_ext::ConvertLayoutOp>(
                 op) ||
             lowersToLinearTransform(op);
    };
    insertBootstrapWaterLine(getOperation(), absoluteWaterline, budget,
                             /*bootstrapLevelsConsumed=*/0,
                             /*includeFloats=*/true, &idCounter,
                             /*onlyHoist=*/false, reducesLevel);
    moveBootstrapsAboveShapeOps(getOperation());
  }
};

}  // namespace heir
}  // namespace mlir
