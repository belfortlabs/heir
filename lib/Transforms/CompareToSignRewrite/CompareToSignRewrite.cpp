#include "lib/Transforms/CompareToSignRewrite/CompareToSignRewrite.h"

#include <utility>

#include "lib/Dialect/MathExt/IR/MathExtOps.h"
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"               // from @llvm-project
#include "mlir/include/mlir/IR/MLIRContext.h"            // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/TypeUtilities.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project
#include "mlir/include/mlir/Transforms/WalkPatternRewriteDriver.h"  // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_COMPARETOSIGNREWRITE
#include "lib/Transforms/CompareToSignRewrite/CompareToSignRewrite.h.inc"

struct CompareToSignRewrite
    : impl::CompareToSignRewriteBase<CompareToSignRewrite> {
  using CompareToSignRewriteBase::CompareToSignRewriteBase;

  // Which of the operands of a comparison the other one is subtracted from.
  enum class Minuend { Lhs, Rhs };

  // Emits 0.5 * (sign(minuend - subtrahend) + 1) and converts the result to
  // `resultType`, the i1 (or tensor of i1) type of the comparison. The
  // operands are floats or statically shaped tensors of floats.
  //
  // The approximation attributes of the comparison `source` carry over to the
  // sign: `degree`, and `domain_lower` and `domain_upper`, which describe the
  // range of lhs - rhs. When the difference is taken the other way round
  // (`negated`), its range is the negated one.
  static Value rewriteToSign(PatternRewriter& rewriter, Location loc,
                             Value minuend, Value subtrahend, Type resultType,
                             Operation* source, bool negated) {
    Type type = minuend.getType();
    auto constant = [&](double value) -> Value {
      FloatAttr element =
          rewriter.getFloatAttr(getElementTypeOrSelf(type), value);
      auto shapedType = dyn_cast<ShapedType>(type);
      if (!shapedType) return arith::ConstantOp::create(rewriter, loc, element);
      return arith::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(shapedType, ArrayRef<Attribute>(element)));
    };
    Value sub = arith::SubFOp::create(rewriter, loc, minuend, subtrahend);
    auto sign = math_ext::SignOp::create(rewriter, loc, sub);
    if (Attribute degree = source->getAttr("degree"))
      sign->setAttr("degree", degree);
    Attribute lower = source->getAttr("domain_lower");
    Attribute upper = source->getAttr("domain_upper");
    auto lowerFloat = dyn_cast_or_null<FloatAttr>(lower);
    auto upperFloat = dyn_cast_or_null<FloatAttr>(upper);
    if (negated && lowerFloat && upperFloat) {
      lower = rewriter.getF64FloatAttr(-upperFloat.getValueAsDouble());
      upper = rewriter.getF64FloatAttr(-lowerFloat.getValueAsDouble());
    }
    if (lower) sign->setAttr("domain_lower", lower);
    if (upper) sign->setAttr("domain_upper", upper);
    Value one = constant(1.0);
    Value half = constant(0.5);
    Value result = arith::AddFOp::create(rewriter, loc, sign, one);
    result = arith::MulFOp::create(rewriter, loc, result, half);
    // Convert back to i1 for consistency with the original op
    return arith::FPToSIOp::create(rewriter, loc, resultType, result);
  }

  // Whether the pattern supports comparisons of this type: a float or integer
  // scalar, or a statically shaped tensor of them (a constant needs the
  // shape).
  static bool hasSupportedType(Value value) {
    auto shapedType = dyn_cast<ShapedType>(value.getType());
    return !shapedType ||
           (isa<RankedTensorType>(shapedType) && shapedType.hasStaticShape());
  }

  // Pattern for arith.cmpf a < b, a <= b, a > b and a >= b, assuming we can
  // multiply with 1/2. Since sign(x) is -1 for x < 0, 0 for x == 0 and 1 for
  // x > 0:
  //   a < b, a <= b -> 0.5*(sign(b - a)+1)
  //   a > b, a >= b -> 0.5*(sign(a - b)+1)
  // The strict and the non-strict comparison only differ for a == b, where
  // this expression is 0.5 for both: an approximate scheme cannot resolve
  // equality, and the polynomial that replaces the sign has a transition
  // region around zero anyway.
  // Note that we ignore ordered/unordered comparison subtletlies here,
  // as this kind of arithmetization assumes no NaN/Inf values anyway.
  struct CmpFOpRewritePattern : public OpRewritePattern<arith::CmpFOp> {
    using OpRewritePattern<arith::CmpFOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(arith::CmpFOp op,
                                  PatternRewriter& rewriter) const override {
      Minuend minuend;
      switch (op.getPredicate()) {
        case arith::CmpFPredicate::OLT:
        case arith::CmpFPredicate::ULT:
        case arith::CmpFPredicate::OLE:
        case arith::CmpFPredicate::ULE:
          minuend = Minuend::Rhs;
          break;
        case arith::CmpFPredicate::OGT:
        case arith::CmpFPredicate::UGT:
        case arith::CmpFPredicate::OGE:
        case arith::CmpFPredicate::UGE:
          minuend = Minuend::Lhs;
          break;
        default:
          // This pattern does not handle equality
          return failure();
      }
      if (!hasSupportedType(op.getLhs()))
        return rewriter.notifyMatchFailure(
            op, "operands must be scalars or statically shaped tensors");

      Value lhs = op.getLhs();
      Value rhs = op.getRhs();
      if (minuend == Minuend::Rhs) std::swap(lhs, rhs);
      rewriter.replaceOp(
          op, rewriteToSign(rewriter, op.getLoc(), lhs, rhs, op.getType(), op,
                            minuend == Minuend::Rhs));
      return success();
    }
  };

  // Same as CmpFOpRewritePattern but for arith.cmpi
  // NOTE: This STILL assumes that we can multiply with 1/2,
  // and will convert the types to f32 before doing the arithmetic!
  // NOTE: This pattern treats unsigned and signed comparisons the same,
  // since the underlying arithmetic rewrite doesn't change anyway.
  // TODO (#1929): Find a way do differentiate between when we're using CKKS
  // and only have cmpi because of index/singless integer loop bounds,
  // and when we are in BGV/BFV world and can't use this pattern (no 0.5)
  struct CmpIOpRewritePattern : public OpRewritePattern<arith::CmpIOp> {
    using OpRewritePattern<arith::CmpIOp>::OpRewritePattern;

    LogicalResult matchAndRewrite(arith::CmpIOp op,
                                  PatternRewriter& rewriter) const override {
      Location loc = op.getLoc();
      Value lhs = op.getLhs();
      Value rhs = op.getRhs();

      Minuend minuend;
      switch (op.getPredicate()) {
        case arith::CmpIPredicate::slt:
        case arith::CmpIPredicate::ult:
        case arith::CmpIPredicate::sle:
        case arith::CmpIPredicate::ule:
          minuend = Minuend::Rhs;
          break;
        case arith::CmpIPredicate::sgt:
        case arith::CmpIPredicate::ugt:
        case arith::CmpIPredicate::sge:
        case arith::CmpIPredicate::uge:
          minuend = Minuend::Lhs;
          break;
        default:
          return failure();  // this pattern does not handle equality
      }
      if (!hasSupportedType(lhs))
        return rewriter.notifyMatchFailure(
            op, "operands must be scalars or statically shaped tensors");

      // Convert to f32 for the arithmetic; a tensor keeps its shape.
      // (index types must be converted to i32 before we can cast to f32)
      auto withElementType = [&](Type elementType) -> Type {
        if (auto shapedType = dyn_cast<ShapedType>(lhs.getType()))
          return shapedType.clone(elementType);
        return elementType;
      };
      if (getElementTypeOrSelf(lhs.getType()).isIndex()) {
        Type i32Type = withElementType(rewriter.getI32Type());
        lhs = arith::IndexCastOp::create(rewriter, loc, i32Type, lhs);
        rhs = arith::IndexCastOp::create(rewriter, loc, i32Type, rhs);
      }
      Type f32Type = withElementType(rewriter.getF32Type());
      lhs = arith::SIToFPOp::create(rewriter, loc, f32Type, lhs);
      rhs = arith::SIToFPOp::create(rewriter, loc, f32Type, rhs);

      if (minuend == Minuend::Rhs) std::swap(lhs, rhs);
      rewriter.replaceOp(
          op, rewriteToSign(rewriter, loc, lhs, rhs, op.getType(), op,
                            minuend == Minuend::Rhs));
      return success();
    }
  };

  // TODO (#1929): Implement patterns for other comparison operations

  void runOnOperation() override {
    MLIRContext* context = &getContext();
    RewritePatternSet patterns(context);

    patterns.add<CmpFOpRewritePattern, CmpIOpRewritePattern>(context);

    (void)walkAndApplyPatterns(getOperation(), std::move(patterns));
  }
};

}  // namespace heir
}  // namespace mlir
