#include "lib/Transforms/LinearKernel/DecomposeProductReductions.h"

#include <cstdint>
#include <utility>
#include <vector>

#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/Transforms/WalkPatternRewriteDriver.h"  // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_DECOMPOSEPRODUCTREDUCTIONS
#include "lib/Transforms/LinearKernel/DecomposeProductReductions.h.inc"

namespace {

// True if `value` is a tensor that holds one everywhere.
bool isOneTensor(Value value) {
  if (matchPattern(value, m_OneFloat()) || matchPattern(value, m_One())) {
    return true;
  }
  if (auto fill = value.getDefiningOp<linalg::FillOp>()) {
    Value filled = fill.getInputs()[0];
    return matchPattern(filled, m_OneFloat()) || matchPattern(filled, m_One());
  }
  return false;
}

// True if the combiner of `op` is the product of its two arguments.
bool isProduct(linalg::ReduceOp op) {
  Block* body = op.getBlock();
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 ||
      !llvm::hasSingleElement(body->without_terminator())) {
    return false;
  }
  Operation& product = body->front();
  if (!isa<arith::MulFOp, arith::MulIOp>(product)) return false;
  Value lhs = product.getOperand(0);
  Value rhs = product.getOperand(1);
  Value in = body->getArgument(0);
  Value acc = body->getArgument(1);
  return ((lhs == in && rhs == acc) || (lhs == acc && rhs == in)) &&
         body->getTerminator()->getOperand(0) == product.getResult(0);
}

struct DecomposeProductReductionPattern
    : public OpRewritePattern<linalg::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter& rewriter) const override {
    if (!isProduct(op)) return failure();
    Location loc = op.getLoc();
    Value input = op.getDpsInputs()[0];
    Value init = op.getDpsInits()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto resultType = dyn_cast<RankedTensorType>(init.getType());
    if (!inputType || !resultType || !inputType.hasStaticShape()) {
      return rewriter.notifyMatchFailure(op, "requires static shapes");
    }
    ArrayRef<int64_t> reduced = op.getDimensions();
    int64_t rank = inputType.getRank();
    int64_t numSlices = 1;
    for (int64_t dim : reduced) numSlices *= inputType.getDimSize(dim);
    if (numSlices == 0) {
      return rewriter.notifyMatchFailure(op, "reduces over no element");
    }

    bool isFloat = isa<FloatType>(resultType.getElementType());
    auto multiply = [&](Value lhs, Value rhs) -> Value {
      if (isFloat) return arith::MulFOp::create(rewriter, loc, lhs, rhs);
      return arith::MulIOp::create(rewriter, loc, lhs, rhs);
    };

    // One slice per index of the reduced dimensions, in row-major order.
    std::vector<Value> factors;
    SmallVector<OpFoldResult> sizes;
    for (int64_t dim = 0; dim < rank; ++dim) {
      bool isReduced = llvm::is_contained(reduced, dim);
      sizes.push_back(
          rewriter.getIndexAttr(isReduced ? 1 : inputType.getDimSize(dim)));
    }
    SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
    for (int64_t slice = 0; slice < numSlices; ++slice) {
      SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
      int64_t remaining = slice;
      for (int64_t dim : llvm::reverse(reduced)) {
        offsets[dim] =
            rewriter.getIndexAttr(remaining % inputType.getDimSize(dim));
        remaining /= inputType.getDimSize(dim);
      }
      factors.push_back(tensor::ExtractSliceOp::create(
          rewriter, loc, resultType, input, offsets, sizes, strides));
    }

    while (factors.size() > 1) {
      std::vector<Value> next;
      for (size_t i = 0; i + 1 < factors.size(); i += 2) {
        next.push_back(multiply(factors[i], factors[i + 1]));
      }
      if (factors.size() % 2 == 1) next.push_back(factors.back());
      factors = std::move(next);
    }
    Value result = factors.front();
    if (!isOneTensor(init)) result = multiply(result, init);
    rewriter.replaceOp(op, result);
    return success();
  }
};

}  // namespace

struct DecomposeProductReductions
    : impl::DecomposeProductReductionsBase<DecomposeProductReductions> {
  using DecomposeProductReductionsBase::DecomposeProductReductionsBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DecomposeProductReductionPattern>(&getContext());
    walkAndApplyPatterns(getOperation(), std::move(patterns));
  }
};

}  // namespace heir
}  // namespace mlir
