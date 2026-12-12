#include "lib/Transforms/ImportUserAnnotations/ImportUserAnnotations.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#include "lib/Dialect/MathExt/IR/MathExtOps.h"
#include "llvm/include/llvm/ADT/DenseMap.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Math/IR/Math.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StructuredOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"         // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"           // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"           // from @llvm-project
#include "mlir/include/mlir/IR/TypeUtilities.h"      // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"              // from @llvm-project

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
  // True if the value is the same in every run, as a constant is.
  bool constant = false;
};

Range join(Range lhs, Range rhs) {
  return {std::min(lhs.lower, rhs.lower), std::max(lhs.upper, rhs.upper),
          lhs.constant && rhs.constant};
}

// The range an annotation gives, if it has both bounds.
std::optional<Range> rangeOf(DictionaryAttr annotation) {
  auto lower = annotation.getAs<FloatAttr>(kDomainLower);
  auto upper = annotation.getAs<FloatAttr>(kDomainUpper);
  if (!lower || !upper) return std::nullopt;
  return Range{lower.getValueAsDouble(), upper.getValueAsDouble()};
}

// The range of the elements of a float constant. A value as large as the
// largest float stands for infinity: torch-mlir initializes a maximum with
// the lowest float.
std::optional<Range> rangeOf(Attribute constant) {
  Range range{std::numeric_limits<double>::infinity(),
              -std::numeric_limits<double>::infinity(), /*constant=*/true};
  auto include = [&](double value) {
    if (std::abs(value) >= std::numeric_limits<float>::max())
      value = std::copysign(std::numeric_limits<double>::infinity(), value);
    // A NaN makes the range one that the check below rejects.
    range.lower = std::isnan(value) ? value : std::min(range.lower, value);
    range.upper = std::max(range.upper, value);
  };
  if (auto value = dyn_cast<FloatAttr>(constant)) {
    include(value.getValueAsDouble());
  } else if (auto elements = dyn_cast<DenseFPElementsAttr>(constant)) {
    if (elements.isSplat()) {
      include(elements.getSplatValue<APFloat>().convertToDouble());
    } else {
      for (const APFloat& value : elements.getValues<APFloat>())
        include(value.convertToDouble());
    }
  } else if (auto floats = dyn_cast<DenseF32ResourceElementsAttr>(constant)) {
    std::optional<ArrayRef<float>> values = floats.tryGetAsArrayRef();
    if (!values) return std::nullopt;
    for (float value : *values) include(value);
  } else if (auto doubles = dyn_cast<DenseF64ResourceElementsAttr>(constant)) {
    std::optional<ArrayRef<double>> values = doubles.tryGetAsArrayRef();
    if (!values) return std::nullopt;
    for (double value : *values) include(value);
  } else {
    return std::nullopt;
  }
  // No element, or a NaN.
  if (!(range.lower <= range.upper)) return std::nullopt;
  return range;
}

Range maximum(Range lhs, Range rhs) {
  return {std::max(lhs.lower, rhs.lower), std::max(lhs.upper, rhs.upper)};
}

Range minimum(Range lhs, Range rhs) {
  return {std::min(lhs.lower, rhs.lower), std::min(lhs.upper, rhs.upper)};
}

// The range of f on `range` for a function f that increases, or one that
// decreases.
Range monotone(Range range, double (*f)(double)) {
  double lower = f(range.lower), upper = f(range.upper);
  return {std::min(lower, upper), std::max(lower, upper)};
}

// The range of f on `range` for an even function f that increases on the
// nonnegative numbers.
Range even(Range range, llvm::function_ref<double(double)> f) {
  double lower = std::abs(range.lower), upper = std::abs(range.upper);
  if (range.lower <= 0 && range.upper >= 0)
    return {f(0), f(std::max(lower, upper))};
  return {f(std::min(lower, upper)), f(std::max(lower, upper))};
}

// The range of base^exponent for a constant exponent.
std::optional<Range> power(Range base, double exponent) {
  auto pow = [&](double value) { return std::pow(value, exponent); };
  if (base.lower >= 0) {
    double lower = pow(base.lower), upper = pow(base.upper);
    return Range{std::min(lower, upper), std::max(lower, upper)};
  }
  if (exponent != std::floor(exponent) || exponent < 0) return std::nullopt;
  if (std::fmod(exponent, 2.0) == 0) return even(base, pow);
  return Range{pow(base.lower), pow(base.upper)};
}

// Whether a select between the operands of a comparison is their maximum
// (true) or their minimum (false). torch-mlir exports each side of a clamp,
// and a maximum or minimum of two values, as such a select.
std::optional<bool> isMaximumSelect(arith::SelectOp select) {
  auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
  if (!cmp) return std::nullopt;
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
  if (select.getTrueValue() == cmp.getLhs() &&
      select.getFalseValue() == cmp.getRhs())
    return keepsLhsIfGreater;
  if (select.getTrueValue() == cmp.getRhs() &&
      select.getFalseValue() == cmp.getLhs())
    return !keepsLhsIfGreater;
  return std::nullopt;
}

bool isMaximum(Operation* op) {
  if (auto select = dyn_cast<arith::SelectOp>(op))
    return isMaximumSelect(select) == std::optional<bool>(true);
  return isa<arith::MaximumFOp, arith::MaxNumFOp>(op);
}

bool isMinimum(Operation* op) {
  if (auto select = dyn_cast<arith::SelectOp>(op))
    return isMaximumSelect(select) == std::optional<bool>(false);
  return isa<arith::MinimumFOp, arith::MinNumFOp>(op);
}

// The two values a maximum, minimum or sum combines. For a select these are
// the operands of its comparison in their order there, which is the order of
// the maximum or minimum that activation-canonicalizations makes of it.
std::pair<Value, Value> combinedValues(Operation* op) {
  if (auto select = dyn_cast<arith::SelectOp>(op)) {
    auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>();
    return {cmp.getLhs(), cmp.getRhs()};
  }
  return {op->getOperand(0), op->getOperand(1)};
}

bool isUnaryMath(Operation* op) {
  StringRef dialect = op->getName().getDialectNamespace();
  return (dialect == "math" || dialect == "math_ext") &&
         op->getNumOperands() == 1 && op->getNumResults() == 1;
}

// The ranges of the values of a function: those the user annotated, those of
// constants, and those that follow from them. A range follows by interval
// arithmetic through the scalar operations of a linalg body and through the
// operations that move elements around. It does not follow through a sum of
// products of two tensors, such as a convolution or a matrix multiplication:
// the bound that holds for every input is far above the values a model
// produces, and a domain that wide costs the approximation its precision.
// Those results need an annotation.
//
// With `exactOnly`, the ranges are bounds that hold for every input and
// every evaluation: a value without a known range is unbounded, and a range
// follows only through the operations FHE evaluates exactly, which excludes
// every function that is approximated.
class Ranges {
 public:
  explicit Ranges(bool exactOnly = false) : exactOnly(exactOnly) {}

  // Records the range the user gave for a value. A value that follows from
  // constants stays one.
  void set(Value value, Range range) {
    auto it = ranges.find(value);
    range.constant = it != ranges.end() && it->second.constant;
    ranges[value] = range;
  }

  // Records a range that follows from other ranges. A range the user gave
  // takes precedence, but a value that follows from constants is one.
  void derive(Value value, Range range) {
    auto [it, inserted] = ranges.insert({value, range});
    if (!inserted && range.constant) it->second.constant = true;
  }

  std::optional<Range> get(Value value) {
    auto it = ranges.find(value);
    if (it != ranges.end()) return it->second;
    Attribute constant;
    if (matchPattern(value, m_Constant(&constant))) {
      std::optional<Range> range = rangeOf(constant);
      if (range) ranges.insert({value, *range});
      return range;
    }
    if (exactOnly && isa<FloatType>(getElementTypeOrSelf(value.getType())))
      return Range{-std::numeric_limits<double>::infinity(),
                   std::numeric_limits<double>::infinity()};
    return std::nullopt;
  }

  // The range of a value that depends on an input of the function.
  std::optional<Range> getVariable(Value value) {
    std::optional<Range> range = get(value);
    if (range && range->constant) return std::nullopt;
    return range;
  }

  // The range of the result of an operation on scalars or, elementwise, on
  // tensors.
  std::optional<Range> resultOf(Operation* op) {
    std::optional<Range> result = compute(op);
    if (!result || std::isnan(result->lower) || std::isnan(result->upper))
      return std::nullopt;
    result->constant = llvm::all_of(op->getOperands(), [&](Value operand) {
      std::optional<Range> range = get(operand);
      return range && range->constant;
    });
    return result;
  }

  // The domain of the function that approximates `op`, in the form the
  // approximation reads it: the range of the operand of a unary function, of
  // the operand a maximum, minimum or power combines with a constant, of a
  // divisor, and of the difference lhs - rhs of a comparison or of a maximum
  // or minimum of two values that both vary.
  std::optional<Range> domainOf(Operation* op) {
    if (isUnaryMath(op)) return getVariable(op->getOperand(0));
    if (isMaximum(op) || isMinimum(op)) {
      auto [lhs, rhs] = combinedValues(op);
      std::optional<Range> left = get(lhs), right = get(rhs);
      if (!left || !right || (left->constant && right->constant))
        return std::nullopt;
      // A maximum or minimum of two values that both vary is approximated as
      // a ReLU of their difference.
      if (!left->constant && !right->constant)
        return Range{left->lower - right->upper, left->upper - right->lower};
      return left->constant ? right : left;
    }
    if (isa<math::PowFOp>(op)) {
      std::optional<Range> exponent = get(op->getOperand(1));
      if (!exponent || !exponent->constant) return std::nullopt;
      return getVariable(op->getOperand(0));
    }
    if (isa<arith::DivFOp>(op)) return getVariable(op->getOperand(1));
    if (isa<arith::CmpFOp>(op)) {
      std::optional<Range> lhs = get(op->getOperand(0));
      std::optional<Range> rhs = get(op->getOperand(1));
      if (!lhs || !rhs || (lhs->constant && rhs->constant)) return std::nullopt;
      return Range{lhs->lower - rhs->upper, lhs->upper - rhs->lower};
    }
    return std::nullopt;
  }

  // The first operation whose domain was a single point. Nothing can be
  // approximated on such a domain, and no other range stands in for it.
  Operation* singlePoint = nullptr;

  // Derives the ranges of the results of a linalg operation from its body.
  // `annotate` sets the domain of each operation of the body that is
  // approximated. Returns true if it set one.
  bool visitLinalg(linalg::LinalgOp op, bool annotate, Builder& builder) {
    Block* body = op.getBlock();
    if (!body || !op.hasPureTensorSemantics()) return false;
    unsigned numInputs = op.getNumDpsInputs();
    unsigned numOutputs = op.getNumDpsInits();
    Operation* yield = body->getTerminator();
    if (yield->getNumOperands() != numOutputs) return false;
    for (unsigned i = 0; i < numInputs; ++i) {
      if (std::optional<Range> range = get(op.getDpsInputOperand(i)->get()))
        derive(body->getArgument(i), *range);
    }

    // The values of the body that depend on an element of an output.
    llvm::DenseSet<Value> accumulated;
    for (unsigned i = 0; i < numOutputs; ++i)
      accumulated.insert(body->getArgument(numInputs + i));
    for (Operation& nested : *body) {
      if (llvm::any_of(nested.getOperands(), [&](Value operand) {
            return accumulated.contains(operand);
          })) {
        accumulated.insert(nested.result_begin(), nested.result_end());
      }
    }

    // A reduction combines an element of the output with a value that does
    // not depend on it. A maximum or minimum of the two has the range that
    // one step gives. A sum is handled below.
    bool isReduction = op.getNumReductionLoops() > 0;
    SmallVector<Value> summands(numOutputs);
    for (unsigned i = 0; i < numOutputs && isReduction; ++i) {
      Value accumulator = body->getArgument(numInputs + i);
      Operation* combiner = yield->getOperand(i).getDefiningOp();
      if (!combiner || combiner->getBlock() != body) continue;
      bool isSum = isa<arith::AddFOp>(combiner);
      if (!isSum && !isMaximum(combiner) && !isMinimum(combiner)) continue;
      auto [lhs, rhs] = combinedValues(combiner);
      Value combined = lhs == accumulator ? rhs : lhs;
      if ((lhs != accumulator && rhs != accumulator) ||
          accumulated.contains(combined))
        continue;
      if (isSum) {
        summands[i] = combined;
      } else if (std::optional<Range> init =
                     get(op.getDpsInitOperand(i)->get())) {
        derive(accumulator, *init);
      }
    }

    for (Operation& nested : *body) {
      if (nested.getNumResults() != 1) continue;
      if (std::optional<Range> range = resultOf(&nested))
        derive(nested.getResult(0), *range);
    }

    for (unsigned i = 0; i < numOutputs; ++i) {
      std::optional<Range> range = get(yield->getOperand(i));
      if (summands[i]) range = sumOf(op, i, summands[i]);
      if (range) derive(op->getResult(i), *range);
    }

    if (!annotate) return false;
    bool annotated = false;
    // A comparison that only selects a maximum or minimum is not approximated
    // itself.
    llvm::DenseSet<Operation*> selecting;
    for (Operation& nested : *body) {
      auto select = dyn_cast<arith::SelectOp>(&nested);
      if (select && isMaximumSelect(select))
        selecting.insert(select.getCondition().getDefiningOp());
    }
    for (Operation& nested : *body) {
      if (selecting.contains(&nested) || nested.hasAttr(kDomainLower) ||
          nested.hasAttr(kDomainUpper))
        continue;
      // The combiner of a maximum or minimum reduction is not a ReLU of a
      // difference; decompose-min-max-reductions reads the range of the
      // elements, which only a constant initial value leaves here.
      if ((isMaximum(&nested) || isMinimum(&nested)) &&
          accumulated.contains(nested.getResult(0)) &&
          llvm::none_of(nested.getOperands(), [&](Value operand) {
            std::optional<Range> range = get(operand);
            return range && range->constant;
          }))
        continue;
      std::optional<Range> domain = domainOf(&nested);
      if (!domain || !std::isfinite(domain->lower) ||
          !std::isfinite(domain->upper))
        continue;
      if (!(domain->lower < domain->upper)) {
        if (!singlePoint) singlePoint = &nested;
        continue;
      }
      nested.setAttr(kDomainLower, builder.getF64FloatAttr(domain->lower));
      nested.setAttr(kDomainUpper, builder.getF64FloatAttr(domain->upper));
      annotated = true;
    }
    return annotated;
  }

  // Derives the range of the result of an operation that is not a linalg
  // operation.
  void visit(Operation* op) {
    if (op->getNumResults() != 1) return;
    std::optional<Range> range;
    if (auto pad = dyn_cast<tensor::PadOp>(op)) {
      range = get(pad.getSource());
      Value padding = pad.getConstantPaddingValue();
      std::optional<Range> padded = padding ? get(padding) : std::nullopt;
      if (!padded) {
        range = std::nullopt;
      } else if (range && std::isfinite(padded->lower) &&
                 std::isfinite(padded->upper)) {
        range = join(*range, *padded);
      } else if (exactOnly) {
        range = std::nullopt;
      }
      // Otherwise the padding is left out of the range: torch-mlir pads the
      // input of a max pool with the lowest float, which no window returns
      // that holds an element of the input.
    } else if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp,
                   tensor::ReshapeOp, tensor::CastOp, tensor::ExtractSliceOp>(
                   op)) {
      range = get(op->getOperand(0));
    } else if (isa<tensor::InsertSliceOp>(op)) {
      std::optional<Range> source = get(op->getOperand(0));
      std::optional<Range> dest = get(op->getOperand(1));
      if (source && dest) range = join(*source, *dest);
    } else if (isa<tensor::ConcatOp>(op)) {
      for (Value operand : op->getOperands()) {
        std::optional<Range> part = get(operand);
        if (!part) {
          range = std::nullopt;
          break;
        }
        range = range ? join(*range, *part) : *part;
      }
    } else {
      range = resultOf(op);
    }
    if (range) derive(op->getResult(0), *range);
  }

 private:
  std::optional<Range> compute(Operation* op) {
    if (op->getNumResults() != 1 ||
        !isa<FloatType>(getElementTypeOrSelf(op->getResult(0).getType())))
      return std::nullopt;
    if (exactOnly) {
      bool dividesByConstant = false;
      if (isa<arith::DivFOp>(op)) {
        std::optional<Range> divisor = get(op->getOperand(1));
        dividesByConstant = divisor && divisor->constant;
      }
      if (!isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::NegFOp,
               arith::ExtFOp, math::FPowIOp>(op) &&
          !dividesByConstant)
        return std::nullopt;
    }
    if (isMaximum(op) || isMinimum(op)) {
      auto [lhs, rhs] = combinedValues(op);
      std::optional<Range> left = get(lhs), right = get(rhs);
      if (!left || !right) return std::nullopt;
      return isMaximum(op) ? maximum(*left, *right) : minimum(*left, *right);
    }
    if (auto select = dyn_cast<arith::SelectOp>(op)) {
      std::optional<Range> ifTrue = get(select.getTrueValue());
      std::optional<Range> ifFalse = get(select.getFalseValue());
      if (!ifTrue || !ifFalse) return std::nullopt;
      return join(*ifTrue, *ifFalse);
    }
    if (isa<math::FPowIOp>(op)) {
      APInt exponent;
      std::optional<Range> base = get(op->getOperand(0));
      if (!base || !matchPattern(op->getOperand(1), m_ConstantInt(&exponent)))
        return std::nullopt;
      return power(*base, static_cast<double>(exponent.getSExtValue()));
    }
    if (isa<math_ext::SignOp>(op)) return Range{-1.0, 1.0};
    if (isa<math::SinOp, math::CosOp>(op)) return Range{-1.0, 1.0};

    SmallVector<Range, 2> operands;
    for (Value operand : op->getOperands()) {
      std::optional<Range> range = get(operand);
      if (!range) return std::nullopt;
      operands.push_back(*range);
    }
    if (operands.size() == 2) {
      Range a = operands[0], b = operands[1];
      if (isa<arith::AddFOp>(op))
        return Range{a.lower + b.lower, a.upper + b.upper};
      if (isa<arith::SubFOp>(op))
        return Range{a.lower - b.upper, a.upper - b.lower};
      if (isa<arith::MulFOp>(op)) {
        if (op->getOperand(0) == op->getOperand(1))
          return even(a, [](double value) { return value * value; });
        return product(a, b);
      }
      if (isa<arith::DivFOp>(op)) {
        // The divisor may not be zero.
        if (b.lower <= 0 && b.upper >= 0) return std::nullopt;
        return product(a, Range{1.0 / b.upper, 1.0 / b.lower});
      }
      if (isa<math::PowFOp>(op) && b.constant && b.lower == b.upper)
        return power(a, b.lower);
      return std::nullopt;
    }
    if (operands.size() != 1) return std::nullopt;
    Range a = operands[0];
    if (isa<arith::NegFOp>(op)) return Range{-a.upper, -a.lower};
    // A change of precision keeps the range, up to rounding.
    if (isa<arith::TruncFOp, arith::ExtFOp>(op)) return a;
    if (isa<math::AbsFOp>(op))
      return even(a, [](double value) { return value; });
    if (isa<math::ExpOp>(op)) return monotone(a, std::exp);
    if (isa<math::Exp2Op>(op)) return monotone(a, std::exp2);
    if (isa<math::ExpM1Op>(op)) return monotone(a, std::expm1);
    if (isa<math::LogOp>(op)) return monotone(a, std::log);
    if (isa<math::Log2Op>(op)) return monotone(a, std::log2);
    if (isa<math::Log10Op>(op)) return monotone(a, std::log10);
    if (isa<math::Log1pOp>(op)) return monotone(a, std::log1p);
    if (isa<math::SqrtOp>(op)) return monotone(a, std::sqrt);
    if (isa<math::CbrtOp>(op)) return monotone(a, std::cbrt);
    if (isa<math::TanhOp>(op)) return monotone(a, std::tanh);
    if (isa<math::AtanOp>(op)) return monotone(a, std::atan);
    if (isa<math::ErfOp>(op)) return monotone(a, std::erf);
    if (isa<math::ErfcOp>(op)) return monotone(a, std::erfc);
    if (isa<math::FloorOp>(op)) return monotone(a, std::floor);
    if (isa<math::CeilOp>(op)) return monotone(a, std::ceil);
    if (isa<math::RoundOp>(op)) return monotone(a, std::round);
    if (isa<math::TruncOp>(op)) return monotone(a, std::trunc);
    if (isa<math_ext::SigmoidOp>(op))
      return monotone(
          a, [](double value) { return 1.0 / (1.0 + std::exp(-value)); });
    if (isa<math::RsqrtOp>(op)) {
      // Not defined at zero or below.
      if (a.lower <= 0) return std::nullopt;
      return monotone(a, [](double value) { return 1.0 / std::sqrt(value); });
    }
    return std::nullopt;
  }

  static std::optional<Range> product(Range a, Range b) {
    // Zero times an infinite bound is zero.
    auto times = [](double x, double y) {
      return x == 0 || y == 0 ? 0 : x * y;
    };
    double corners[] = {times(a.lower, b.lower), times(a.lower, b.upper),
                        times(a.upper, b.lower), times(a.upper, b.upper)};
    return Range{*std::min_element(std::begin(corners), std::end(corners)),
                 *std::max_element(std::begin(corners), std::end(corners))};
  }

  // The range of output `index` of a reduction that adds `summand` up over
  // its reduction dimensions, starting from the initial value of the output.
  // Only a sum over one tensor has a range: see the comment on this class.
  std::optional<Range> sumOf(linalg::LinalgOp op, unsigned index,
                             Value summand) {
    Block* body = op.getBlock();
    unsigned numTensors = 0;
    for (unsigned i = 0; i < op.getNumDpsInputs(); ++i) {
      if (body->getArgument(i).use_empty()) continue;
      std::optional<Range> range = get(body->getArgument(i));
      if (!range || !range->constant || range->lower != range->upper)
        ++numTensors;
    }
    std::optional<Range> init = get(op.getDpsInitOperand(index)->get());
    std::optional<Range> range = get(summand);
    if (numTensors > 1 || !init || !range) return std::nullopt;
    double count = 1;
    auto sizes = op.getStaticLoopRanges();
    auto iterators = op.getIteratorTypesArray();
    for (unsigned dim = 0; dim < iterators.size(); ++dim) {
      if (iterators[dim] != utils::IteratorType::reduction) continue;
      if (ShapedType::isDynamic(sizes[dim])) return std::nullopt;
      count *= sizes[dim];
    }
    return Range{init->lower + count * range->lower,
                 init->upper + count * range->upper,
                 init->constant && range->constant};
  }

  llvm::DenseMap<Value, Range> ranges;
  bool exactOnly;
};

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
    Ranges ranges;

    for (unsigned i = 0; i < func.getNumArguments(); ++i) {
      Attribute attr = func.getArgAttr(i, kUserAttr);
      if (!attr) continue;
      auto annotation = dyn_cast<DictionaryAttr>(attr);
      if (!annotation) {
        return func.emitOpError()
               << "expected the " << kUserAttr << " attribute of argument " << i
               << " to be a dictionary";
      }
      for (NamedAttribute entry : annotation) {
        StringRef name = entry.getName().getValue();
        if (name == kDomainLower || name == kDomainUpper) continue;
        func.setArgAttr(i, entry.getName(), entry.getValue());
      }
      if (!func.isExternal()) {
        if (std::optional<Range> range = rangeOf(annotation))
          ranges.set(func.getArgument(i), *range);
      }
      func.removeArgAttr(i, builder.getStringAttr(kUserAttr));
    }

    // A domain that is already on a linalg operation is the range of the
    // tensor it reads, if it reads one tensor. Earlier exports give the
    // ranges this way. The domain of a comparison is the range of the
    // difference of its operands, which is the range of the tensor only if
    // the tensor is compared with zero.
    func.walk([&](linalg::LinalgOp op) {
      std::optional<Range> domain = domainOn(op);
      Value input = domain ? tensorReadBy(op) : Value();
      if (input) ranges.derive(input, *domain);
    });

    // The bounds that hold for every input.
    Ranges bounds(/*exactOnly=*/true);

    LogicalResult result = success();
    func.walk([&](Operation* op) {
      if (failed(result)) return;
      // The operation reads its operands before it defines its results.
      bool hasDomain = op->hasAttr(kDomainLower) || op->hasAttr(kDomainUpper);
      setDomain(op, ranges, builder);
      if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
        if (hasDomain) restrictDomain(linalgOp, bounds, builder);
        bounds.visitLinalg(linalgOp, /*annotate=*/false, builder);
        // The body of a named operation is not part of its printed form, and
        // a domain the operation came with is the one of its body. A domain
        // is on one operation only: the passes that move the operations of a
        // body out of it merge their attributes with those of the generic.
        bool annotate = isa<linalg::GenericOp>(op) && !hasDomain;
        if (ranges.visitLinalg(linalgOp, annotate, builder)) {
          op->removeAttr(kDomainLower);
          op->removeAttr(kDomainUpper);
        }
        if (Operation* nested = ranges.singlePoint) {
          std::optional<Range> domain = ranges.domainOf(nested);
          result = nested->emitOpError()
                   << "would be approximated on the single point "
                   << domain->lower
                   << ", the range its operands were annotated with; give "
                      "them a range of nonzero width";
          return;
        }
      } else if (!op->getParentOfType<linalg::LinalgOp>()) {
        ranges.visit(op);
        bounds.visit(op);
      }
      Attribute attr = op->getAttr(kUserAttr);
      if (!attr) return;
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
        std::optional<Range> range =
            rangeOf(cast<DictionaryAttr>(annotations[i]));
        if (!range) continue;
        // A calibrated range with a margin can reach past a bound that holds
        // on every input, for example above zero for a negated square.
        if (std::optional<Range> bound = bounds.get(op->getResult(i))) {
          // Adding zero turns a negative zero into zero.
          double lower = std::max(range->lower, bound->lower) + 0.0;
          double upper = std::min(range->upper, bound->upper) + 0.0;
          if (lower < upper) range = Range{lower, upper};
        }
        ranges.set(op->getResult(i), *range);
      }
      op->removeAttr(kUserAttr);
    });
    return result;
  }

  // True if every comparison in the body of `op` has a zero on one side.
  bool comparesWithZeroOnly(linalg::LinalgOp op) {
    Block* body = op.getBlock();
    if (!body) return false;
    auto isZero = [&](Value value) {
      auto arg = dyn_cast<BlockArgument>(value);
      if (arg && arg.getOwner() == body &&
          arg.getArgNumber() < op.getNumDpsInputs())
        value = op.getDpsInputOperand(arg.getArgNumber())->get();
      return matchPattern(value, m_AnyZeroFloat());
    };
    return llvm::all_of(*body, [&](Operation& nested) {
      auto cmp = dyn_cast<arith::CmpFOp>(&nested);
      return !cmp || isZero(cmp.getLhs()) || isZero(cmp.getRhs());
    });
  }

  // The tensor whose range the domain of `op` is: the only tensor it reads
  // that is not a constant.
  Value tensorReadBy(linalg::LinalgOp op) {
    if (!comparesWithZeroOnly(op)) return Value();
    Value input;
    for (OpOperand* operand : op.getDpsInputOperands()) {
      Value value = operand->get();
      if (!isa<ShapedType>(value.getType()) ||
          matchPattern(value, m_Constant()))
        continue;
      if (input && input != value) return Value();
      input = value;
    }
    return input;
  }

  // Restricts the domain `op` came with to the bounds that hold for the
  // tensor it reads on every input. A calibrated range with a margin can
  // reach past such a bound, for example above zero for the negated sum of
  // squares that an exponential reads.
  void restrictDomain(linalg::LinalgOp op, Ranges& bounds, Builder& builder) {
    std::optional<Range> domain = domainOn(op);
    Value input = domain ? tensorReadBy(op) : Value();
    std::optional<Range> bound = input ? bounds.get(input) : std::nullopt;
    if (!bound) return;
    // Adding zero turns a negative zero into zero.
    double lower = std::max(domain->lower, bound->lower) + 0.0;
    double upper = std::min(domain->upper, bound->upper) + 0.0;
    if (!(lower < upper)) return;
    if (lower != domain->lower)
      op->setAttr(kDomainLower, builder.getF64FloatAttr(lower));
    if (upper != domain->upper)
      op->setAttr(kDomainUpper, builder.getF64FloatAttr(upper));
  }

  // The domain a linalg operation has.
  std::optional<Range> domainOn(linalg::LinalgOp op) {
    auto lower = dyn_cast_or_null<FloatAttr>(op->getAttr(kDomainLower));
    auto upper = dyn_cast_or_null<FloatAttr>(op->getAttr(kDomainUpper));
    if (!lower || !upper) return std::nullopt;
    return Range{lower.getValueAsDouble(), upper.getValueAsDouble()};
  }

  // Sets the domain of a linalg operation to the range of its operands that
  // depend on an input of the function.
  void setDomain(Operation* op, Ranges& ranges, Builder& builder) {
    if (!isa<linalg::LinalgOp>(op)) return;
    if (op->hasAttr(kDomainLower) || op->hasAttr(kDomainUpper)) return;
    std::optional<Range> domain;
    for (Value operand : op->getOperands()) {
      std::optional<Range> range = ranges.getVariable(operand);
      if (!range) continue;
      domain = domain ? join(*domain, *range) : *range;
    }
    if (!domain || !std::isfinite(domain->lower) ||
        !std::isfinite(domain->upper))
      return;
    op->setAttr(kDomainLower, builder.getF64FloatAttr(domain->lower));
    op->setAttr(kDomainUpper, builder.getF64FloatAttr(domain->upper));
  }
};

}  // namespace
}  // namespace heir
}  // namespace mlir
