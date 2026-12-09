#include "lib/Transforms/LinearKernel/DecomposeMinMaxReductions.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "llvm/include/llvm/ADT/APFloat.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StructuredOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AffineMap.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"      // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/include/mlir/Transforms/WalkPatternRewriteDriver.h"  // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_DECOMPOSEMINMAXREDUCTIONS
#include "lib/Transforms/LinearKernel/DecomposeMinMaxReductions.h.inc"

namespace {

constexpr StringRef kDomainLower = "domain_lower";
constexpr StringRef kDomainUpper = "domain_upper";
constexpr StringRef kDegree = "degree";

// A reduction `init = extremum(init, input)` over `dims` of `input`.
struct Reduction {
  Value input;
  Value init;
  SmallVector<int64_t> dims;
  bool isMax;
  // The maximum or minimum in the body of the reduction.
  Operation* combiner;
};

// Whether `combined` is the maximum or the minimum of `in` and `acc`.
std::optional<bool> matchExtremum(Value combined, Value in, Value acc) {
  Operation* def = combined.getDefiningOp();
  if (!def) return std::nullopt;
  bool isMax = isa<arith::MaximumFOp, arith::MaxNumFOp>(def);
  bool isMin = isa<arith::MinimumFOp, arith::MinNumFOp>(def);
  if (!isMax && !isMin) return std::nullopt;
  Value lhs = def->getOperand(0);
  Value rhs = def->getOperand(1);
  if (!((lhs == in && rhs == acc) || (lhs == acc && rhs == in))) {
    return std::nullopt;
  }
  return isMax;
}

std::optional<Reduction> matchReduce(linalg::ReduceOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1) {
    return std::nullopt;
  }
  Block* body = op.getBlock();
  std::optional<bool> isMax =
      matchExtremum(body->getTerminator()->getOperand(0), body->getArgument(0),
                    body->getArgument(1));
  if (!isMax) return std::nullopt;
  Reduction reduction;
  reduction.input = op.getDpsInputs()[0];
  reduction.init = op.getDpsInits()[0];
  reduction.dims.assign(op.getDimensions().begin(), op.getDimensions().end());
  reduction.isMax = *isMax;
  reduction.combiner = body->getTerminator()->getOperand(0).getDefiningOp();
  return reduction;
}

// torch's `max(dim)` and `min(dim)`: the first result is the extremum, the
// second the index where it is found.
std::optional<Reduction> matchGenericWithIndex(linalg::GenericOp op) {
  if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 2 ||
      !op->getResult(1).use_empty()) {
    return std::nullopt;
  }
  Block* body = op.getBody();
  std::optional<bool> isMax =
      matchExtremum(body->getTerminator()->getOperand(0), body->getArgument(0),
                    body->getArgument(1));
  if (!isMax) return std::nullopt;

  Reduction reduction;
  SmallVector<AffineExpr> kept;
  for (auto [dim, type] : llvm::enumerate(op.getIteratorTypesArray())) {
    if (type == utils::IteratorType::reduction) {
      reduction.dims.push_back(dim);
    } else {
      kept.push_back(getAffineDimExpr(dim, op.getContext()));
    }
  }
  // The input is read in loop order, and the result keeps the order of the
  // loops that are not reduced.
  AffineMap projection =
      AffineMap::get(op.getNumLoops(), 0, kept, op.getContext());
  if (reduction.dims.empty() ||
      !op.getMatchingIndexingMap(op.getDpsInputOperand(0)).isIdentity() ||
      op.getMatchingIndexingMap(op.getDpsInitOperand(0)) != projection) {
    return std::nullopt;
  }
  reduction.input = op.getDpsInputs()[0];
  reduction.init = op.getDpsInits()[0];
  reduction.isMax = *isMax;
  reduction.combiner = body->getTerminator()->getOperand(0).getDefiningOp();
  return reduction;
}

// True if `value` is a float constant that never wins the extremum.
bool isIdentity(Value value, bool isMax) {
  APFloat constant(0.0);
  if (!value || !matchPattern(value, m_ConstantFloat(&constant))) return false;
  if (constant.isNegative() != isMax) return false;
  return constant.isInfinity() || constant.isLargest();
}

bool isIdentityTensor(Value value, bool isMax) {
  if (isIdentity(value, isMax)) return true;
  if (auto fill = value.getDefiningOp<linalg::FillOp>()) {
    return isIdentity(fill.getInputs()[0], isMax);
  }
  return false;
}

// Replaces result 0 of `op` by the decomposed reduction.
LogicalResult decompose(Operation* op, const Reduction& reduction,
                        PatternRewriter& rewriter) {
  Location loc = op->getLoc();
  auto inputType = dyn_cast<RankedTensorType>(reduction.input.getType());
  auto resultType = dyn_cast<RankedTensorType>(reduction.init.getType());
  if (!inputType || !resultType || !inputType.hasStaticShape() ||
      !isa<FloatType>(resultType.getElementType())) {
    return rewriter.notifyMatchFailure(
        op, "requires static shapes and a float element type");
  }
  int64_t rank = inputType.getRank();
  int64_t numSlices = 1;
  for (int64_t dim : reduction.dims) numSlices *= inputType.getDimSize(dim);
  if (numSlices == 0) {
    return rewriter.notifyMatchFailure(op, "reduces over no element");
  }

  // One slice per index of the reduced dimensions, in row-major order.
  std::vector<Value> operands;
  SmallVector<OpFoldResult> sizes;
  for (int64_t dim = 0; dim < rank; ++dim) {
    bool isReduced = llvm::is_contained(reduction.dims, dim);
    sizes.push_back(
        rewriter.getIndexAttr(isReduced ? 1 : inputType.getDimSize(dim)));
  }
  SmallVector<OpFoldResult> strides(rank, rewriter.getIndexAttr(1));
  for (int64_t slice = 0; slice < numSlices; ++slice) {
    SmallVector<OpFoldResult> offsets(rank, rewriter.getIndexAttr(0));
    int64_t remaining = slice;
    for (int64_t dim : llvm::reverse(reduction.dims)) {
      offsets[dim] =
          rewriter.getIndexAttr(remaining % inputType.getDimSize(dim));
      remaining /= inputType.getDimSize(dim);
    }
    operands.push_back(tensor::ExtractSliceOp::create(
        rewriter, loc, resultType, reduction.input, offsets, sizes, strides));
  }
  if (!isIdentityTensor(reduction.init, reduction.isMax)) {
    operands.push_back(reduction.init);
  }

  // max(a, b) = b + max(a - b, 0) and min(a, b) = a - max(a - b, 0).
  Value zeros = arith::ConstantOp::create(rewriter, loc,
                                          rewriter.getZeroAttr(resultType));
  // The attributes are on the reduction or on the extremum in its body.
  auto attribute = [&](StringRef name) {
    Attribute attr = reduction.combiner->getAttr(name);
    return attr ? attr : op->getAttr(name);
  };
  auto lower = dyn_cast_or_null<FloatAttr>(attribute(kDomainLower));
  auto upper = dyn_cast_or_null<FloatAttr>(attribute(kDomainUpper));
  while (operands.size() > 1) {
    std::vector<Value> next;
    for (size_t i = 0; i + 1 < operands.size(); i += 2) {
      Value a = operands[i];
      Value b = operands[i + 1];
      Value diff = arith::SubFOp::create(rewriter, loc, a, b);
      auto relu = arith::MaximumFOp::create(rewriter, loc, diff, zeros);
      if (lower && upper) {
        double range = upper.getValueAsDouble() - lower.getValueAsDouble();
        relu->setAttr(kDomainLower, rewriter.getF64FloatAttr(-range));
        relu->setAttr(kDomainUpper, rewriter.getF64FloatAttr(range));
      }
      if (Attribute degree = attribute(kDegree)) {
        relu->setAttr(kDegree, degree);
      }
      if (reduction.isMax) {
        next.push_back(arith::AddFOp::create(rewriter, loc, b, relu));
      } else {
        next.push_back(arith::SubFOp::create(rewriter, loc, a, relu));
      }
    }
    if (operands.size() % 2 == 1) next.push_back(operands.back());
    operands = std::move(next);
  }
  rewriter.replaceAllUsesWith(op->getResult(0), operands.front());
  rewriter.eraseOp(op);
  return success();
}

struct DecomposeReducePattern : public OpRewritePattern<linalg::ReduceOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::ReduceOp op,
                                PatternRewriter& rewriter) const override {
    std::optional<Reduction> reduction = matchReduce(op);
    if (!reduction) return failure();
    return decompose(op, *reduction, rewriter);
  }
};

struct DecomposeGenericWithIndexPattern
    : public OpRewritePattern<linalg::GenericOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::GenericOp op,
                                PatternRewriter& rewriter) const override {
    std::optional<Reduction> reduction = matchGenericWithIndex(op);
    if (!reduction) return failure();
    return decompose(op, *reduction, rewriter);
  }
};

}  // namespace

struct DecomposeMinMaxReductions
    : impl::DecomposeMinMaxReductionsBase<DecomposeMinMaxReductions> {
  using DecomposeMinMaxReductionsBase::DecomposeMinMaxReductionsBase;

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<DecomposeReducePattern, DecomposeGenericWithIndexPattern>(
        &getContext());
    walkAndApplyPatterns(getOperation(), std::move(patterns));
  }
};

}  // namespace heir
}  // namespace mlir
