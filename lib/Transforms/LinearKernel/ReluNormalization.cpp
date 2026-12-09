#include "lib/Transforms/LinearKernel/ReluNormalization.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "llvm/include/llvm/ADT/APFloat.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/DenseSet.h"              // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/StringExtras.h"          // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"             // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"               // from @llvm-project

#define DEBUG_TYPE "relu-normalization"

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_RELUNORMALIZATION
#include "lib/Transforms/LinearKernel/ReluNormalization.h.inc"

namespace {

// Statistics of an operation's result and of its input.
constexpr StringRef kResult = "calib_out_";
constexpr StringRef kInput = "calib_in_";
// Statistics of a function argument, as attributes of the argument.
constexpr StringRef kArgument = "calib.out_";

// The approximations of ReLU on [-1, 1], cheapest first, with the worst-case
// error of each as built by `polynomial-approximation`: a Caratheodory-Fejer
// polynomial of the given degree, or the composite-sign method (degree 0).
struct Rung {
  const char* name;
  int degree;
  double error;
};
constexpr Rung kRungs[] = {{"deg5", 5, 0.03831},
                           {"deg15", 15, 0.01246},
                           {"deg31", 31, 0.007325},
                           {"deg63", 63, 0.004836},
                           {"composite", 0, 0.0003606}};
constexpr int kNumRungs = 5;

// Reads a list of floats from an array, dense-array or dense-elements
// attribute, or from a string of comma-separated numbers.
std::optional<std::vector<double>> readFloats(Attribute attr) {
  std::vector<double> values;
  if (auto dense = dyn_cast_or_null<DenseF64ArrayAttr>(attr)) {
    for (double value : dense.asArrayRef()) values.push_back(value);
  } else if (auto dense = dyn_cast_or_null<DenseF32ArrayAttr>(attr)) {
    for (float value : dense.asArrayRef()) values.push_back(value);
  } else if (auto elements = dyn_cast_or_null<DenseFPElementsAttr>(attr)) {
    for (APFloat value : elements.getValues<APFloat>())
      values.push_back(value.convertToDouble());
  } else if (auto array = dyn_cast_or_null<ArrayAttr>(attr)) {
    for (Attribute element : array) {
      auto value = dyn_cast<FloatAttr>(element);
      if (!value) return std::nullopt;
      values.push_back(value.getValueAsDouble());
    }
  } else if (auto text = dyn_cast_or_null<StringAttr>(attr)) {
    SmallVector<StringRef> parts;
    text.getValue().split(parts, ',', -1, /*KeepEmpty=*/false);
    for (StringRef part : parts) {
      double value = 0;
      if (part.trim().getAsDouble(value)) return std::nullopt;
      values.push_back(value);
    }
  } else {
    return std::nullopt;
  }
  return values;
}

// A constant of type `type` whose value at each index is `values[c]`, with
// `c` the index along `channelDim`; a splat if `channelDim` is negative.
Value channelConstant(OpBuilder& b, Location loc, RankedTensorType type,
                      int64_t channelDim, ArrayRef<double> values) {
  auto floatType = cast<FloatType>(type.getElementType());
  auto toElement = [&](double value) {
    APFloat element(value);
    bool losesInfo = false;
    element.convert(floatType.getFloatSemantics(), APFloat::rmNearestTiesToEven,
                    &losesInfo);
    return element;
  };
  if (channelDim < 0)
    return arith::ConstantOp::create(
        b, loc, type, DenseElementsAttr::get(type, toElement(values[0])));
  int64_t stride = 1;
  for (int64_t i = channelDim + 1; i < type.getRank(); ++i)
    stride *= type.getDimSize(i);
  int64_t channels = type.getDimSize(channelDim);
  std::vector<APFloat> elements;
  elements.reserve(type.getNumElements());
  for (int64_t i = 0; i < type.getNumElements(); ++i)
    elements.push_back(toElement(values[(i / stride) % channels]));
  return arith::ConstantOp::create(
      b, loc, type, DenseElementsAttr::get(type, ArrayRef<APFloat>(elements)));
}

// What is known about the values of a tensor on calibration inputs: their
// minimum and maximum, and their typical magnitude, per channel along
// `channelDim` or for the whole tensor if `channelDim` is negative.
struct Statistics {
  int64_t channelDim = -1;
  std::vector<double> min, max, magnitude;

  int64_t channels() const { return min.size(); }

  Statistics wholeTensor() const {
    Statistics result;
    result.min = {*std::min_element(min.begin(), min.end())};
    result.max = {*std::max_element(max.begin(), max.end())};
    double sum = 0;
    for (double value : magnitude) sum += value;
    result.magnitude = {sum / magnitude.size()};
    return result;
  }
};

// The statistics a front end attached to a value of the given type, read
// through `get` from the operation that produces it or from a function
// argument.
std::optional<Statistics> readStatistics(function_ref<Attribute(StringRef)> get,
                                         StringRef prefix,
                                         RankedTensorType type) {
  Attribute minAttr = get((prefix + "channel_min").str());
  if (!minAttr) return std::nullopt;
  Statistics result;
  if (auto attr =
          dyn_cast_or_null<IntegerAttr>(get((prefix + "channel_dim").str())))
    result.channelDim = attr.getInt();
  auto minima = readFloats(minAttr);
  auto maxima = readFloats(get((prefix + "channel_max").str()));
  auto means = readFloats(get((prefix + "abs_mean").str()));
  int64_t channels = 1;
  if (result.channelDim >= 0) {
    if (result.channelDim >= type.getRank()) return std::nullopt;
    channels = type.getDimSize(result.channelDim);
  }
  if (!minima || !maxima || !means ||
      static_cast<int64_t>(minima->size()) != channels ||
      static_cast<int64_t>(maxima->size()) != channels ||
      static_cast<int64_t>(means->size()) != channels)
    return std::nullopt;
  result.min = *minima;
  result.max = *maxima;
  result.magnitude = *means;
  return result;
}

std::optional<Statistics> readStatistics(Operation* op, StringRef prefix,
                                         RankedTensorType type) {
  return readStatistics([&](StringRef name) { return op->getAttr(name); },
                        prefix, type);
}

// The values of a constant tensor per channel along `channelDim`, or its
// single value if it is a splat. Fails if the constant varies along another
// dimension.
std::optional<std::vector<double>> constantPerChannel(Value value,
                                                      int64_t channelDim) {
  DenseFPElementsAttr attr;
  if (!matchPattern(value, m_Constant(&attr))) return std::nullopt;
  if (attr.isSplat())
    return std::vector<double>{attr.getSplatValue<APFloat>().convertToDouble()};
  auto type = dyn_cast<RankedTensorType>(attr.getType());
  if (!type || channelDim < 0 || channelDim >= type.getRank())
    return std::nullopt;
  int64_t stride = 1;
  for (int64_t i = channelDim + 1; i < type.getRank(); ++i)
    stride *= type.getDimSize(i);
  int64_t channels = type.getDimSize(channelDim);
  std::vector<double> values(channels);
  int64_t index = 0;
  for (APFloat element : attr.getValues<APFloat>()) {
    int64_t channel = (index / stride) % channels;
    double v = element.convertToDouble();
    if (index / stride < channels && index % stride == 0)
      values[channel] = v;
    else if (values[channel] != v)
      return std::nullopt;
    ++index;
  }
  return values;
}

std::optional<double> constantSplat(Value value) {
  auto values = constantPerChannel(value, -1);
  if (!values) return std::nullopt;
  return (*values)[0];
}

// The statistics of a value: those of its producer, or derived from the
// statistics of the producer's operands for operations whose effect on a
// range is known.
std::optional<Statistics> statisticsOf(Value value, int depth = 0) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  if (!type || !type.hasStaticShape() || depth > 16) return std::nullopt;
  if (auto argument = dyn_cast<BlockArgument>(value)) {
    auto func = dyn_cast<func::FuncOp>(argument.getOwner()->getParentOp());
    if (!func || !argument.getOwner()->isEntryBlock()) return std::nullopt;
    return readStatistics(
        [&](StringRef name) {
          return func.getArgAttr(argument.getArgNumber(), name);
        },
        kArgument, type);
  }
  Operation* op = value.getDefiningOp();
  if (!op) return std::nullopt;
  if (auto own = readStatistics(op, kResult, type)) return own;

  // Applies `fn(statistics entry, constant entry)` per channel.
  auto withConstant = [&](Value operand, Value constant,
                          auto fn) -> std::optional<Statistics> {
    auto stats = statisticsOf(operand, depth + 1);
    if (!stats) return std::nullopt;
    auto values = constantPerChannel(constant, stats->channelDim);
    if (!values) {
      // A constant per channel, applied to statistics of the whole tensor.
      if (stats->channelDim >= 0 || type.getRank() != 4) return std::nullopt;
      values = constantPerChannel(constant, 1);
      if (!values) return std::nullopt;
      Statistics expanded;
      expanded.channelDim = 1;
      expanded.min.assign(values->size(), stats->min[0]);
      expanded.max.assign(values->size(), stats->max[0]);
      expanded.magnitude.assign(values->size(), stats->magnitude[0]);
      stats = expanded;
    }
    for (int64_t c = 0; c < stats->channels(); ++c)
      fn(*stats, c, (*values)[values->size() == 1 ? 0 : c]);
    return stats;
  };
  auto shift = [](Statistics& s, int64_t c, double k) {
    s.min[c] += k;
    s.max[c] += k;
  };
  auto scale = [](Statistics& s, int64_t c, double k) {
    double a = s.min[c] * k, b = s.max[c] * k;
    s.min[c] = std::min(a, b);
    s.max[c] = std::max(a, b);
    s.magnitude[c] *= std::abs(k);
  };
  // The sum or difference of two values with statistics.
  auto combine = [&](Value lhs, Value rhs,
                     bool subtract) -> std::optional<Statistics> {
    auto a = statisticsOf(lhs, depth + 1);
    auto b = statisticsOf(rhs, depth + 1);
    if (!a || !b) return std::nullopt;
    if (a->channelDim != b->channelDim || a->channels() != b->channels()) {
      a = a->wholeTensor();
      b = b->wholeTensor();
    }
    for (int64_t c = 0; c < a->channels(); ++c) {
      double lo = subtract ? a->min[c] - b->max[c] : a->min[c] + b->min[c];
      double hi = subtract ? a->max[c] - b->min[c] : a->max[c] + b->max[c];
      a->min[c] = lo;
      a->max[c] = hi;
      a->magnitude[c] = std::max(a->magnitude[c], b->magnitude[c]);
    }
    return a;
  };

  if (auto add = dyn_cast<arith::AddFOp>(op)) {
    if (auto s = withConstant(add.getLhs(), add.getRhs(), shift)) return s;
    if (auto s = withConstant(add.getRhs(), add.getLhs(), shift)) return s;
    return combine(add.getLhs(), add.getRhs(), /*subtract=*/false);
  }
  if (auto sub = dyn_cast<arith::SubFOp>(op)) {
    if (auto s = withConstant(
            sub.getLhs(), sub.getRhs(),
            [&](Statistics& st, int64_t c, double k) { shift(st, c, -k); }))
      return s;
    return combine(sub.getLhs(), sub.getRhs(), /*subtract=*/true);
  }
  if (auto mul = dyn_cast<arith::MulFOp>(op)) {
    if (auto s = withConstant(mul.getLhs(), mul.getRhs(), scale)) return s;
    return withConstant(mul.getRhs(), mul.getLhs(), scale);
  }
  if (auto div = dyn_cast<arith::DivFOp>(op)) {
    return withConstant(
        div.getLhs(), div.getRhs(),
        [&](Statistics& st, int64_t c, double k) { scale(st, c, 1.0 / k); });
  }
  if (isa<arith::MaximumFOp, arith::MinimumFOp>(op)) {
    bool isMax = isa<arith::MaximumFOp>(op);
    for (int i : {0, 1}) {
      auto bound = constantSplat(op->getOperand(1 - i));
      if (!bound) continue;
      auto stats = statisticsOf(op->getOperand(i), depth + 1);
      if (!stats) return std::nullopt;
      for (int64_t c = 0; c < stats->channels(); ++c) {
        stats->min[c] = isMax ? std::max(stats->min[c], *bound)
                              : std::min(stats->min[c], *bound);
        stats->max[c] = isMax ? std::max(stats->max[c], *bound)
                              : std::min(stats->max[c], *bound);
      }
      return stats;
    }
    return std::nullopt;
  }
  if (isa<arith::ExtFOp, arith::TruncFOp, tensor::CastOp>(op))
    return statisticsOf(op->getOperand(0), depth + 1);
  if (auto transpose = dyn_cast<linalg::TransposeOp>(op)) {
    auto stats = statisticsOf(transpose.getInput(), depth + 1);
    if (!stats || stats->channelDim < 0) return stats;
    ArrayRef<int64_t> permutation = transpose.getPermutation();
    for (int64_t i = 0, e = permutation.size(); i < e; ++i) {
      if (permutation[i] == stats->channelDim) {
        stats->channelDim = i;
        break;
      }
    }
    return stats;
  }
  // A part of a tensor or a tensor in another shape: the channels survive
  // only if their dimension does.
  if (isa<tensor::ExtractSliceOp, tensor::PadOp, tensor::ExpandShapeOp,
          tensor::CollapseShapeOp>(op)) {
    Value source = op->getOperand(0);
    auto stats = statisticsOf(source, depth + 1);
    if (!stats) return std::nullopt;
    auto sourceType = cast<RankedTensorType>(source.getType());
    bool keepsChannels = stats->channelDim >= 0 &&
                         sourceType.getRank() == type.getRank() &&
                         sourceType.getDimSize(stats->channelDim) ==
                             type.getDimSize(stats->channelDim);
    if (!keepsChannels) stats = stats->wholeTensor();
    if (auto pad = dyn_cast<tensor::PadOp>(op)) {
      Value padValue = pad.getConstantPaddingValue();
      if (!padValue || !matchPattern(padValue, m_AnyZeroFloat()))
        return std::nullopt;
      for (int64_t c = 0; c < stats->channels(); ++c) {
        stats->min[c] = std::min(stats->min[c], 0.0);
        stats->max[c] = std::max(stats->max[c], 0.0);
      }
    }
    return stats;
  }
  return std::nullopt;
}

}  // namespace

struct ReluNormalization : impl::ReluNormalizationBase<ReluNormalization> {
  using ReluNormalizationBase::ReluNormalizationBase;

  int fixedRung = -1;
  bool perChannelMode = true;

  // `max(x - k, 0)` with its input scaled to [-1, 1] per channel, or a null
  // value if `x - k` was never positive on the calibration inputs.
  // `alwaysPositive` is set if it was never negative, in which case the
  // result is `x - k`.
  Value shiftedRelu(OpBuilder& b, Location loc, Value x, double k,
                    const Statistics& stats, bool& alwaysPositive) {
    auto type = cast<RankedTensorType>(x.getType());
    int64_t channels = stats.channels();
    std::vector<double> bounds(channels);
    double tensorBound = 0;
    bool neverPositive = true;
    alwaysPositive = true;
    for (int64_t c = 0; c < channels; ++c) {
      double lo = stats.min[c] - k, hi = stats.max[c] - k;
      // The sign is taken as fixed only if the range widened by the margin
      // keeps it.
      double center = (lo + hi) / 2, radius = margin * (hi - lo) / 2;
      if (center + radius > 0) neverPositive = false;
      if (center - radius < 0) alwaysPositive = false;
      bounds[c] = std::max(std::abs(lo), std::abs(hi));
      tensorBound = std::max(tensorBound, bounds[c]);
    }
    Value shifted = x;
    if (k != 0) {
      Value offset = channelConstant(b, loc, type, -1, ArrayRef<double>(k));
      shifted = arith::SubFOp::create(b, loc, x, offset);
    }
    if (neverPositive) return nullptr;
    if (alwaysPositive) return shifted;

    // A channel that was constant on every calibration input gets the bound
    // of the tensor.
    std::vector<double> scales(channels), inverses(channels), ratios;
    for (int64_t c = 0; c < channels; ++c) {
      bool live = bounds[c] > 0;
      scales[c] = margin * (live ? bounds[c] : tensorBound);
      inverses[c] = 1.0 / scales[c];
      if (live) ratios.push_back(stats.magnitude[c] / scales[c]);
    }
    std::sort(ratios.begin(), ratios.end());
    double ratio = ratios[ratios.size() / 2];

    int chosen = fixedRung;
    if (chosen < 0) {
      chosen = kNumRungs - 1;
      for (int i = 0; i < kNumRungs; ++i) {
        if (kRungs[i].error <= tau * ratio) {
          chosen = i;
          break;
        }
      }
    }
    LLVM_DEBUG(llvm::dbgs()
               << "relu-normalization: " << channels << " channels, shift " << k
               << ", ratio " << ratio << ", " << kRungs[chosen].name << "\n");

    Value zero = channelConstant(b, loc, type, -1, ArrayRef<double>(0.0));
    // One bound for the whole tensor is the domain of the approximation, so
    // no multiplication is needed.
    bool uniform = channels == 1;
    Value scaled = shifted;
    if (!uniform) {
      Value inverse = channelConstant(b, loc, type, stats.channelDim, inverses);
      scaled = arith::MulFOp::create(b, loc, shifted, inverse);
    }
    double domain = uniform ? scales[0] : 1.0;
    auto unitRelu = arith::MaximumFOp::create(b, loc, scaled, zero);
    unitRelu->setAttr("domain_lower", b.getF64FloatAttr(-domain));
    unitRelu->setAttr("domain_upper", b.getF64FloatAttr(domain));
    if (kRungs[chosen].degree == 0) {
      unitRelu->setAttr("relu_method", b.getStringAttr("composite"));
    } else {
      unitRelu->setAttr("relu_method", b.getStringAttr("polynomial"));
      unitRelu->setAttr("degree", b.getI32IntegerAttr(kRungs[chosen].degree));
    }
    if (uniform) return unitRelu.getResult();
    Value scale = channelConstant(b, loc, type, stats.channelDim, scales);
    return arith::MulFOp::create(b, loc, unitRelu.getResult(), scale);
  }

  void runOnOperation() override {
    for (int i = 0; i < kNumRungs; ++i)
      if (rung == kRungs[i].name) fixedRung = i;
    if (fixedRung < 0 && rung != "auto") {
      getOperation()->emitError()
          << "rung must be auto, deg5, deg15, deg31, deg63 or composite";
      return signalPassFailure();
    }
    perChannelMode = mode == "per-channel";
    if (!perChannelMode && mode != "per-tensor") {
      getOperation()->emitError() << "mode must be per-channel or per-tensor";
      return signalPassFailure();
    }

    // A clamp is `min(max(x, lo), hi)`; a maximum or minimum alone is a clamp
    // with one bound.
    struct Clamp {
      Operation* root;
      // The operation that takes the input.
      Operation* first;
      Value input;
      std::optional<double> lower, upper;
    };
    std::vector<Clamp> clamps;
    // Maxima and minima of two values.
    std::vector<Operation*> pairs;
    llvm::DenseSet<Operation*> inner;
    auto boundOf = [](Operation* op, Value& input) -> std::optional<double> {
      for (int i : {0, 1}) {
        if (auto bound = constantSplat(op->getOperand(1 - i))) {
          input = op->getOperand(i);
          return bound;
        }
      }
      return std::nullopt;
    };
    getOperation()->walk<WalkOrder::PostOrder>([&](Operation* op) {
      if (!isa<arith::MaximumFOp, arith::MinimumFOp>(op) || inner.count(op))
        return;
      auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
      if (!type || !type.hasStaticShape() ||
          !isa<FloatType>(type.getElementType()))
        return;
      Clamp clamp{op, op, nullptr, std::nullopt, std::nullopt};
      auto bound = boundOf(op, clamp.input);
      if (!bound) {
        pairs.push_back(op);
        return;
      }
      (isa<arith::MaximumFOp>(op) ? clamp.lower : clamp.upper) = bound;
      clamps.push_back(clamp);
    });
    // Join a minimum with the maximum that feeds it.
    for (Clamp& clamp : clamps) {
      if (!clamp.upper) continue;
      auto maximum = clamp.input.getDefiningOp<arith::MaximumFOp>();
      if (!maximum || !maximum->hasOneUse()) continue;
      Value input;
      auto lower = boundOf(maximum, input);
      if (!lower || *lower >= *clamp.upper) continue;
      clamp.lower = lower;
      clamp.input = input;
      clamp.first = maximum;
      inner.insert(maximum);
    }

    for (Clamp& clamp : clamps) {
      if (inner.count(clamp.root)) continue;
      auto stats = statisticsOf(clamp.input);
      if (!stats) {
        if (auto type = dyn_cast<RankedTensorType>(clamp.input.getType()))
          stats = readStatistics(clamp.first, kInput, type);
      }
      if (!stats) continue;
      if (!perChannelMode) stats = stats->wholeTensor();

      OpBuilder b(clamp.root);
      Location loc = clamp.root->getLoc();
      auto type = cast<RankedTensorType>(clamp.input.getType());
      // clamp(x, lo, hi) = lo + max(x - lo, 0) - max(x - hi, 0)
      Value result = clamp.input;
      if (clamp.lower) {
        bool alwaysPositive;
        Value relu = shiftedRelu(b, loc, clamp.input, *clamp.lower, *stats,
                                 alwaysPositive);
        auto lower = [&]() {
          return channelConstant(b, loc, type, -1,
                                 ArrayRef<double>(*clamp.lower));
        };
        if (alwaysPositive) {
          result = clamp.input;
        } else if (!relu) {
          result = lower();
        } else if (*clamp.lower == 0) {
          result = relu;
        } else {
          result = arith::AddFOp::create(b, loc, relu, lower());
        }
      }
      if (clamp.upper) {
        bool alwaysPositive;
        Value relu = shiftedRelu(b, loc, clamp.input, *clamp.upper, *stats,
                                 alwaysPositive);
        if (relu) result = arith::SubFOp::create(b, loc, result, relu);
      }
      clamp.root->getResult(0).replaceAllUsesWith(result);
    }
    for (Clamp& clamp : clamps) {
      if (clamp.root->use_empty()) clamp.root->erase();
    }
    for (Operation* maximum : inner) {
      if (maximum->use_empty()) maximum->erase();
    }

    // max(a, b) = b + max(a - b, 0) and min(a, b) = a - max(a - b, 0).
    for (Operation* op : pairs) {
      Value a = op->getOperand(0), b = op->getOperand(1);
      OpBuilder builder(op);
      Location loc = op->getLoc();
      Value difference = arith::SubFOp::create(builder, loc, a, b);
      auto stats = statisticsOf(difference);
      if (!stats) {
        difference.getDefiningOp()->erase();
        continue;
      }
      // The front end may have recorded the range of the difference, which
      // is narrower than what the ranges of the two values imply.
      auto lower = op->getAttrOfType<FloatAttr>("calib_diff_min");
      auto upper = op->getAttrOfType<FloatAttr>("calib_diff_max");
      for (int64_t c = 0; c < stats->channels(); ++c) {
        if (lower)
          stats->min[c] = std::max(stats->min[c], lower.getValueAsDouble());
        if (upper)
          stats->max[c] = std::min(stats->max[c], upper.getValueAsDouble());
      }
      if (!perChannelMode) stats = stats->wholeTensor();
      bool isMax = isa<arith::MaximumFOp>(op);
      bool alwaysPositive;
      Value relu =
          shiftedRelu(builder, loc, difference, 0, *stats, alwaysPositive);
      Value result;
      if (!relu) {
        result = isMax ? b : a;
      } else if (alwaysPositive) {
        result = isMax ? a : b;
      } else if (isMax) {
        result = arith::AddFOp::create(builder, loc, b, relu);
      } else {
        result = arith::SubFOp::create(builder, loc, a, relu);
      }
      op->getResult(0).replaceAllUsesWith(result);
      op->erase();
      if (difference.use_empty()) difference.getDefiningOp()->erase();
    }

    // Functions approximated on a domain that the front end did not give:
    // the range of the input, widened by the margin. A positive range stays
    // positive, as a reciprocal or a square root requires.
    auto setDomain = [&](Operation* op, Value input) {
      if (op->hasAttr("domain_lower")) return;
      auto stats = statisticsOf(input);
      if (!stats) return;
      Statistics whole = stats->wholeTensor();
      double lo = whole.min[0], hi = whole.max[0];
      double center = (lo + hi) / 2;
      double radius = margin * (hi - lo) / 2;
      Builder builder(op->getContext());
      op->setAttr("domain_lower", builder.getF64FloatAttr(
                                      lo > 0 ? lo / margin : center - radius));
      op->setAttr("domain_upper", builder.getF64FloatAttr(
                                      hi < 0 ? hi / margin : center + radius));
    };
    getOperation()->walk([&](Operation* op) {
      StringRef dialect = op->getName().getDialectNamespace();
      if ((dialect == "math" || dialect == "math_ext") &&
          op->getNumOperands() == 1) {
        setDomain(op, op->getOperand(0));
      } else if (auto div = dyn_cast<arith::DivFOp>(op)) {
        if (!matchPattern(div.getRhs(), m_Constant()))
          setDomain(op, div.getRhs());
      }
    });

    // Later rewrites change what an operation computes, so the statistics
    // are dropped once they are used.
    getOperation()->walk([&](Operation* op) {
      SmallVector<StringAttr> names;
      for (NamedAttribute attr : op->getAttrs())
        if (attr.getName().getValue().starts_with("calib_"))
          names.push_back(attr.getName());
      for (StringAttr name : names) op->removeAttr(name);
      auto func = dyn_cast<func::FuncOp>(op);
      if (!func) return;
      for (unsigned i = 0, e = func.getNumArguments(); i < e; ++i) {
        SmallVector<StringAttr> argNames;
        DictionaryAttr attrs = func.getArgAttrDict(i);
        if (!attrs) continue;
        for (NamedAttribute attr : attrs)
          if (attr.getName().getValue().starts_with("calib."))
            argNames.push_back(attr.getName());
        for (StringAttr name : argNames) func.removeArgAttr(i, name);
      }
    });
  }
};

}  // namespace heir
}  // namespace mlir
