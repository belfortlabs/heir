#include "lib/Transforms/LinearKernel/DecomposeSecretMatmul.h"

#include <cstdint>
#include <vector>

#include "lib/Analysis/SecretnessAnalysis/SecretnessAnalysis.h"
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlow/Utils.h"     // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlowFramework.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StructuredOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AffineMap.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"         // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"     // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_DECOMPOSESECRETMATMUL
#include "lib/Transforms/LinearKernel/DecomposeSecretMatmul.h.inc"

namespace {

// True if `op` is a product of two float matrices of static shape, or of two
// batches of them, with the same element type throughout.
bool isStaticFloatMatmul(Operation* op) {
  if (!isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op)) return false;
  auto linalgOp = cast<linalg::LinalgOp>(op);
  if (!linalgOp.hasPureTensorSemantics() || linalgOp.hasDynamicShape()) {
    return false;
  }
  Type elementType =
      cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
  if (!isa<FloatType>(elementType)) return false;
  for (Value operand : op->getOperands()) {
    if (cast<RankedTensorType>(operand.getType()).getElementType() !=
        elementType) {
      return false;
    }
  }
  for (AffineMap map : linalgOp.getIndexingMapsArray()) {
    if (!map.isProjectedPermutation()) return false;
  }
  return true;
}

void decompose(linalg::LinalgOp op) {
  OpBuilder builder(op);
  Location loc = op->getLoc();
  SmallVector<int64_t> loopRanges = op.getStaticLoopRanges();
  unsigned numLoops = loopRanges.size();
  Type elementType =
      cast<RankedTensorType>(op->getResult(0).getType()).getElementType();
  AffineMap identity = builder.getMultiDimIdentityMap(numLoops);
  SmallVector<utils::IteratorType> parallel(numLoops,
                                            utils::IteratorType::parallel);

  // Each input, copied to every point of the loops that reads it.
  SmallVector<Value> factors;
  for (OpOperand* input : op.getDpsInputOperands()) {
    Value init = tensor::EmptyOp::create(builder, loc, loopRanges, elementType);
    auto broadcast = linalg::GenericOp::create(
        builder, loc, init.getType(), input->get(), init,
        ArrayRef<AffineMap>{op.getMatchingIndexingMap(input), identity},
        parallel, [](OpBuilder& b, Location l, ValueRange args) {
          linalg::YieldOp::create(b, l, args[0]);
        });
    factors.push_back(broadcast.getResult(0));
  }
  Value product = arith::MulFOp::create(builder, loc, factors[0], factors[1]);

  OpOperand* init = op.getDpsInitOperand(0);
  auto sum = linalg::GenericOp::create(
      builder, loc, init->get().getType(), product, init->get(),
      ArrayRef<AffineMap>{identity, op.getMatchingIndexingMap(init)},
      op.getIteratorTypesArray(),
      [](OpBuilder& b, Location l, ValueRange args) {
        Value added = arith::AddFOp::create(b, l, args[0], args[1]);
        linalg::YieldOp::create(b, l, added);
      });
  op->getResult(0).replaceAllUsesWith(sum.getResult(0));
  op->erase();
}

}  // namespace

struct DecomposeSecretMatmul
    : impl::DecomposeSecretMatmulBase<DecomposeSecretMatmul> {
  using DecomposeSecretMatmulBase::DecomposeSecretMatmulBase;

  void runOnOperation() override {
    DataFlowSolver solver;
    dataflow::loadBaselineAnalyses(solver);
    solver.load<SecretnessAnalysis>();
    if (failed(solver.initializeAndRun(getOperation()))) {
      getOperation()->emitOpError() << "failed to run the secretness analysis";
      signalPassFailure();
      return;
    }

    std::vector<linalg::LinalgOp> products;
    getOperation()->walk([&](Operation* op) {
      if (!isStaticFloatMatmul(op)) return;
      auto linalgOp = cast<linalg::LinalgOp>(op);
      if (isSecret(linalgOp.getDpsInputs()[0], &solver) &&
          isSecret(linalgOp.getDpsInputs()[1], &solver)) {
        products.push_back(linalgOp);
      }
    });
    for (linalg::LinalgOp op : products) decompose(op);
  }
};

}  // namespace heir
}  // namespace mlir
