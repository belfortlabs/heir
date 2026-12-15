#include "lib/Transforms/ImportUserAnnotations/ImportUserAnnotations.h"

#include <algorithm>
#include <optional>
#include <utility>

#include "llvm/include/llvm/ADT/DenseMap.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"               // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_IMPORTUSERANNOTATIONS
#include "lib/Transforms/ImportUserAnnotations/ImportUserAnnotations.h.inc"

namespace {

constexpr StringRef kUserAttr = "mlir.user";
constexpr StringRef kDomainLower = "domain_lower";
constexpr StringRef kDomainUpper = "domain_upper";

struct Range {
  double lower;
  double upper;
};

// The value of a bound, if it is a number.
std::optional<double> boundOf(Attribute bound) {
  if (auto value = dyn_cast<FloatAttr>(bound)) return value.getValueAsDouble();
  if (auto value = dyn_cast<IntegerAttr>(bound))
    return value.getValue().roundToDouble(!value.getType().isUnsignedInteger());
  return std::nullopt;
}

// The range an annotation gives, if it gives one. An annotation with only one
// bound, or with a bound that is not a number, is an error. `emitError`
// starts the error message with the annotation it is about.
FailureOr<std::optional<Range>> rangeOf(
    DictionaryAttr annotation,
    llvm::function_ref<InFlightDiagnostic()> emitError) {
  Attribute lower = annotation.get(kDomainLower);
  Attribute upper = annotation.get(kDomainUpper);
  if (!lower && !upper) return std::optional<Range>();
  if (!lower || !upper) {
    emitError() << " to have both " << kDomainLower << " and " << kDomainUpper;
    return failure();
  }
  std::optional<double> lowerValue = boundOf(lower);
  std::optional<double> upperValue = boundOf(upper);
  if (!lowerValue || !upperValue) {
    emitError() << " to have a number as " << kDomainLower << " and as "
                << kDomainUpper;
    return failure();
  }
  return std::optional<Range>(Range{*lowerValue, *upperValue});
}

// The value of all elements of a constant, if they have the same value.
// torch-mlir exports tensor literals as resources.
std::optional<double> uniformValueOf(Attribute constant) {
  if (auto value = dyn_cast<FloatAttr>(constant))
    return value.getValueAsDouble();
  if (auto resource = dyn_cast<DenseResourceElementsAttr>(constant)) {
    ShapedType type = resource.getType();
    ArrayRef<char> data = resource.getData();
    if (data.empty() || !type.hasStaticShape() ||
        !DenseElementsAttr::isValidRawBuffer(type, data))
      return std::nullopt;
    constant = DenseElementsAttr::getFromRawBuffer(type, data);
  }
  auto elements = dyn_cast<DenseFPElementsAttr>(constant);
  if (!elements || elements.getNumElements() == 0) return std::nullopt;
  APFloat first = *elements.value_begin<APFloat>();
  if (!elements.isSplat() &&
      !llvm::all_of(elements.getValues<APFloat>(), [&](const APFloat& value) {
        return value.bitwiseIsEqual(first);
      }))
    return std::nullopt;
  return first.convertToDouble();
}

// The value a scalar of a generic's body has in every iteration, if it is a
// constant: a constant outside the generic, or the element of a constant
// input whose elements all have the same value.
std::optional<double> constantOf(linalg::GenericOp generic, Value scalar) {
  Attribute constant;
  if (auto arg = dyn_cast<BlockArgument>(scalar)) {
    if (arg.getOwner() != generic.getBody() ||
        arg.getArgNumber() >= generic.getNumDpsInputs())
      return std::nullopt;
    if (!matchPattern(generic.getDpsInputOperand(arg.getArgNumber())->get(),
                      m_Constant(&constant)))
      return std::nullopt;
  } else if (!matchPattern(scalar, m_Constant(&constant))) {
    return std::nullopt;
  }
  return uniformValueOf(constant);
}

// The range of the result of a generic that computes the maximum or minimum
// of an input and a constant, as torch-mlir exports each side of a clamp:
// a comparison of the two and a select between them. An activation such as
// ReLU6 is exported as two of these, and only the input of the first is a
// value the user could annotate.
std::optional<Range> clampedRange(linalg::GenericOp generic,
                                  const llvm::DenseMap<Value, Range>& ranges) {
  if (generic.getNumDpsInits() != 1 || generic.getNumReductionLoops() != 0)
    return std::nullopt;
  Block* body = generic.getBody();
  auto select =
      body->getTerminator()->getOperand(0).getDefiningOp<arith::SelectOp>();
  if (!select || select->getBlock() != body) return std::nullopt;
  auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
  if (!cmp || cmp->getBlock() != body) return std::nullopt;

  bool keepsLhsIfGreater;
  switch (cmp.getPredicate()) {
    case arith::CmpFPredicate::UGT:
    case arith::CmpFPredicate::UGE:
    case arith::CmpFPredicate::OGT:
    case arith::CmpFPredicate::OGE:
      keepsLhsIfGreater = true;
      break;
    case arith::CmpFPredicate::ULT:
    case arith::CmpFPredicate::ULE:
    case arith::CmpFPredicate::OLT:
    case arith::CmpFPredicate::OLE:
      keepsLhsIfGreater = false;
      break;
    default:
      return std::nullopt;
  }
  bool isMax;
  if (select.getTrueValue() == cmp.getLhs() &&
      select.getFalseValue() == cmp.getRhs()) {
    isMax = keepsLhsIfGreater;
  } else if (select.getTrueValue() == cmp.getRhs() &&
             select.getFalseValue() == cmp.getLhs()) {
    isMax = !keepsLhsIfGreater;
  } else {
    return std::nullopt;
  }

  // One side is a constant and the other an input with a known range.
  for (auto [variable, bound] :
       {std::pair<Value, Value>{cmp.getLhs(), cmp.getRhs()},
        std::pair<Value, Value>{cmp.getRhs(), cmp.getLhs()}}) {
    std::optional<double> constant = constantOf(generic, bound);
    auto arg = dyn_cast<BlockArgument>(variable);
    if (!constant || !arg || arg.getOwner() != body ||
        arg.getArgNumber() >= generic.getNumDpsInputs())
      continue;
    auto it =
        ranges.find(generic.getDpsInputOperand(arg.getArgNumber())->get());
    if (it == ranges.end()) continue;
    Range range = it->second;
    if (isMax) {
      range.lower = std::max(range.lower, *constant);
      range.upper = std::max(range.upper, *constant);
    } else {
      range.lower = std::min(range.lower, *constant);
      range.upper = std::min(range.upper, *constant);
    }
    // A range of one point is no domain to approximate a function on.
    if (range.lower < range.upper) return range;
    return std::nullopt;
  }
  return std::nullopt;
}

// Whether a scalar of a linalg operation's body is in the range of the
// operation's annotated inputs: an input with a range, an input that is a
// constant, or a constant.
bool isInputOrConstant(linalg::LinalgOp op, Value scalar,
                       const llvm::DenseMap<Value, Range>& ranges) {
  if (auto arg = dyn_cast<BlockArgument>(scalar)) {
    if (arg.getOwner() != op.getBlock() ||
        arg.getArgNumber() >= op.getNumDpsInputs())
      return false;
    Value input = op.getDpsInputOperand(arg.getArgNumber())->get();
    return ranges.contains(input) || matchPattern(input, m_Constant());
  }
  return matchPattern(scalar, m_Constant());
}

// Whether the range of a linalg operation's inputs is a domain for every
// operation in its body that reads a domain. Passes such as
// LinalgCanonicalizations and ActivationCanonicalizations copy the domain of a
// generic to the operations in its body. An operation that reads a value the
// body computes, such as the tanh of a GELU, must not get the range of the
// generic's inputs. Additions, subtractions and multiplications read no domain.
bool isDomainOfBody(linalg::LinalgOp op,
                    const llvm::DenseMap<Value, Range>& ranges) {
  WalkResult result = op.getBlock()->walk([&](Operation* inner) {
    if (isa<linalg::YieldOp, arith::ConstantOp, arith::AddFOp, arith::SubFOp,
            arith::MulFOp, arith::NegFOp>(inner))
      return WalkResult::advance();
    for (Value operand : inner->getOperands()) {
      if (isa<FloatType>(operand.getType()) &&
          !isInputOrConstant(op, operand, ranges))
        return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return !result.wasInterrupted();
}

struct ImportUserAnnotations
    : impl::ImportUserAnnotationsBase<ImportUserAnnotations> {
  using ImportUserAnnotationsBase::ImportUserAnnotationsBase;

  void runOnOperation() override {
    for (func::FuncOp func : getOperation().getOps<func::FuncOp>()) {
      if (failed(importFunction(func))) return signalPassFailure();
    }
  }

  LogicalResult importFunction(func::FuncOp func) {
    Builder builder(func.getContext());
    llvm::DenseMap<Value, Range> ranges;

    for (unsigned i = 0; i < func.getNumArguments(); ++i) {
      Attribute attr = func.getArgAttr(i, kUserAttr);
      if (!attr) continue;
      auto annotation = dyn_cast<DictionaryAttr>(attr);
      if (!annotation) {
        return func.emitOpError()
               << "expected the " << kUserAttr << " attribute of argument " << i
               << " to be a dictionary";
      }
      FailureOr<std::optional<Range>> range = rangeOf(annotation, [&] {
        return func.emitOpError() << "expected the " << kUserAttr
                                  << " attribute of argument " << i;
      });
      if (failed(range)) return failure();
      for (NamedAttribute entry : annotation) {
        StringRef name = entry.getName().getValue();
        if (name == kDomainLower || name == kDomainUpper) continue;
        func.setArgAttr(i, entry.getName(), entry.getValue());
      }
      if (*range && !func.isExternal())
        ranges.insert({func.getArgument(i), **range});
      func.removeArgAttr(i, builder.getStringAttr(kUserAttr));
    }

    LogicalResult result = success();
    func.walk([&](Operation* op) {
      if (failed(result)) return;
      // The operation reads its operands before it defines its results.
      setDomain(op, ranges, builder);
      Attribute attr = op->getAttr(kUserAttr);
      if (!attr) {
        if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
          if (std::optional<Range> range = clampedRange(generic, ranges))
            ranges.insert({generic->getResult(0), *range});
        }
        return;
      }
      auto annotations = dyn_cast<ArrayAttr>(attr);
      if (!annotations || annotations.size() > op->getNumResults() ||
          !llvm::all_of(annotations, [](Attribute annotation) {
            return isa<DictionaryAttr>(annotation);
          })) {
        result = op->emitOpError()
                 << "expected the " << kUserAttr
                 << " attribute to be an array with a dictionary per result";
        return;
      }
      for (unsigned i = 0; i < annotations.size(); ++i) {
        FailureOr<std::optional<Range>> range =
            rangeOf(cast<DictionaryAttr>(annotations[i]), [&] {
              return op->emitOpError() << "expected the " << kUserAttr
                                       << " attribute of result " << i;
            });
        if (failed(range)) {
          result = failure();
          return;
        }
        if (*range) ranges.insert({op->getResult(i), **range});
      }
      op->removeAttr(kUserAttr);
    });
    return result;
  }

  // Sets the domain of a linalg operation to the range of its annotated
  // operands.
  void setDomain(Operation* op, const llvm::DenseMap<Value, Range>& ranges,
                 Builder& builder) {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!linalgOp) return;
    if (op->hasAttr(kDomainLower) || op->hasAttr(kDomainUpper)) return;
    // Only these operations give their domain to the operations in their
    // body.
    if (isa<linalg::GenericOp, linalg::MapOp>(op) &&
        !isDomainOfBody(linalgOp, ranges))
      return;
    std::optional<Range> domain;
    for (Value operand : op->getOperands()) {
      auto it = ranges.find(operand);
      if (it == ranges.end()) continue;
      if (!domain) {
        domain = it->second;
        continue;
      }
      domain->lower = std::min(domain->lower, it->second.lower);
      domain->upper = std::max(domain->upper, it->second.upper);
    }
    if (!domain) return;
    op->setAttr(kDomainLower, builder.getF64FloatAttr(domain->lower));
    op->setAttr(kDomainUpper, builder.getF64FloatAttr(domain->upper));
  }
};

}  // namespace
}  // namespace heir
}  // namespace mlir
