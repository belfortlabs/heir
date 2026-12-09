#include "lib/Transforms/LinalgFuseLinearOps/LinalgFuseLinearOps.h"

#include <cassert>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

#include "lib/Analysis/SecretnessAnalysis/SecretnessAnalysis.h"
#include "llvm/include/llvm/ADT/APFloat.h"                 // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"               // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/TypeSwitch.h"              // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlow/Utils.h"     // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlowFramework.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"      // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Traits.h"              // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StructuredOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AffineExpr.h"    // from @llvm-project
#include "mlir/include/mlir/IR/AffineMap.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/IRMapping.h"     // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"      // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"      // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"     // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"         // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"    // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Pass/Pass.h"     // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"  // from @llvm-project
#include "mlir/include/mlir/Transforms/GreedyPatternRewriteDriver.h"  // from @llvm-project

namespace mlir {
namespace heir {

#define GEN_PASS_DEF_LINALGFUSELINEAROPS
#include "lib/Transforms/LinalgFuseLinearOps/LinalgFuseLinearOps.h.inc"

namespace {

bool accumulatesIntoOuts(Operation* linearOp) {
  if (isa<linalg::BatchMatmulOp, linalg::BatchMatvecOp, linalg::BatchMmt4DOp,
          linalg::BatchReduceMatmulOp, linalg::BatchVecmatOp,
          linalg::ContractOp, linalg::Conv1DNcwFcwOp, linalg::Conv1DNwcWcfOp,
          linalg::Conv1DOp, linalg::Conv2DNchwFchwOp, linalg::Conv2DNchwFchwQOp,
          linalg::Conv2DNgchwFgchwOp, linalg::Conv2DNgchwGfchwOp,
          linalg::Conv2DNgchwGfchwQOp, linalg::Conv2DNhwcFhwcOp,
          linalg::Conv2DNhwcFhwcQOp, linalg::Conv2DNhwcHwcfOp,
          linalg::Conv2DNhwcHwcfQOp, linalg::Conv2DNhwgcGfhwcOp,
          linalg::Conv2DNhwgcGfhwcQOp, linalg::Conv2DOp,
          linalg::Conv3DNcdhwFcdhwOp, linalg::Conv3DNdhwcDhwcfOp,
          linalg::Conv3DNdhwcDhwcfQOp, linalg::Conv3DOp,
          linalg::DepthwiseConv1DNcwCwOp, linalg::DepthwiseConv1DNwcWcOp,
          linalg::DepthwiseConv1DNwcWcmOp, linalg::DepthwiseConv2DNchwChwOp,
          linalg::DepthwiseConv2DNhwcHwcOp, linalg::DepthwiseConv2DNhwcHwcQOp,
          linalg::DepthwiseConv2DNhwcHwcmOp, linalg::DepthwiseConv2DNhwcHwcmQOp,
          linalg::DepthwiseConv3DNcdhwCdhwOp,
          linalg::DepthwiseConv3DNdhwcDhwcOp,
          linalg::DepthwiseConv3DNdhwcDhwcmOp, linalg::DotOp, linalg::MatmulOp,
          linalg::MatvecOp, linalg::Mmt4DOp, linalg::PoolingNchwMaxOp,
          linalg::PoolingNchwSumOp, linalg::PoolingNcwMaxOp,
          linalg::PoolingNcwSumOp, linalg::PoolingNdhwcMaxOp,
          linalg::PoolingNdhwcMinOp, linalg::PoolingNdhwcSumOp,
          linalg::PoolingNhwcMaxOp, linalg::PoolingNhwcMaxUnsignedOp,
          linalg::PoolingNhwcMinOp, linalg::PoolingNhwcMinUnsignedOp,
          linalg::PoolingNhwcSumOp, linalg::PoolingNwcMaxOp,
          linalg::PoolingNwcMaxUnsignedOp, linalg::PoolingNwcMinOp,
          linalg::PoolingNwcMinUnsignedOp, linalg::PoolingNwcSumOp,
          linalg::QuantizedBatchMatmulOp, linalg::QuantizedMatmulOp,
          linalg::ReduceOp, linalg::VecmatOp>(linearOp)) {
    return true;
  }

  // Check if a generic op uses addi or addf on the outs's corresponding block
  // argument just before yielding it.
  if (auto generic = dyn_cast<linalg::GenericOp>(linearOp)) {
    if (generic.getNumDpsInits() != 1) return false;
    Block* body = generic.getBody();
    auto yieldOp = cast<linalg::YieldOp>(body->getTerminator());
    Value yieldedValue = yieldOp.getOperand(0);
    auto addOp = yieldedValue.getDefiningOp();
    if (!addOp) return false;
    if (isa<arith::AddFOp, arith::AddIOp>(addOp)) {
      Value lhs = addOp->getOperand(0);
      Value rhs = addOp->getOperand(1);
      Value outBlockArg = body->getArgument(generic.getNumDpsInputs());
      if (lhs == outBlockArg || rhs == outBlockArg) {
        return true;
      }
    }
  }

  return false;
}

// Given an op (add, sub, div, mul), try to find a linalg op whose op result is
// used by this op, populate `linearOp` with that result, and populate
// `rawOperand` with the other operand of `op`. Fail if no such linalg op can be
// found.
//
// The fusion rewrites the linalg op in place, so its result must have no other
// use: any other user would otherwise see the scaled or shifted result. For
// the same reason a subtraction or division only fuses when the linalg op is
// its left operand: `a - linear(x)` and `a / linear(x)` are not `linear(x)`
// with a changed initializer or changed weights.
template <typename OpTy>
LogicalResult findLinearOpAndOperand(OpTy op, Operation*& linearOp,
                                     Value& rawOperand) {
  Value lhs = op.getLhs();
  Value rhs = op.getRhs();

  auto isFusableLinearOp = [](Value value) {
    Operation* defOp = value.getDefiningOp();
    return defOp && isa<linalg::LinalgOp>(defOp) &&
           !isa<linalg::BroadcastOp, linalg::FillOp, linalg::TransposeOp>(
               defOp) &&
           value.hasOneUse();
  };

  if (isFusableLinearOp(lhs)) {
    linearOp = lhs.getDefiningOp();
    rawOperand = rhs;
    return success();
  }
  bool isCommutative = std::is_same_v<OpTy, arith::AddFOp> ||
                       std::is_same_v<OpTy, arith::MulFOp>;
  if (isCommutative && isFusableLinearOp(rhs)) {
    linearOp = rhs.getDefiningOp();
    rawOperand = lhs;
    return success();
  }
  return failure();
}

static void moveSliceBefore(Operation* op, Operation* target) {
  if (!op) return;
  if (op->getBlock() != target->getBlock() || op->isBeforeInBlock(target))
    return;
  for (Value operand : op->getOperands()) {
    moveSliceBefore(operand.getDefiningOp(), target);
  }
  op->moveBefore(target);
}

// If `scaleVal`, which has the shape of a linear op's result, is a vector
// laid out along dimension `channelDim` of that shape and repeated along all
// other dimensions, returns the vector.
Value findChannelVector(Value scaleVal, int64_t channelDim) {
  auto type = cast<ShapedType>(scaleVal.getType());
  if (auto broadcast = scaleVal.getDefiningOp<linalg::BroadcastOp>()) {
    Value input = broadcast.getInput();
    if (cast<ShapedType>(input.getType()).getRank() != 1) return Value();
    // The one dimension the broadcast does not add is the input's.
    if (llvm::is_contained(broadcast.getDimensions(), channelDim))
      return Value();
    return input;
  }
  if (auto expand = scaleVal.getDefiningOp<tensor::ExpandShapeOp>()) {
    Value source = expand.getSrc();
    auto sourceType = cast<ShapedType>(source.getType());
    if (sourceType.getRank() != 1 || !type.hasStaticShape()) return Value();
    // Every other dimension has size one when this one holds all elements.
    if (type.getDimSize(channelDim) != type.getNumElements()) return Value();
    return source;
  }
  return Value();
}

// If the constant `attr` varies along dimension `channelDim` only, returns
// its values along that dimension as a constant vector.
DenseElementsAttr findChannelVector(Attribute attr, int64_t channelDim) {
  auto dense = dyn_cast<DenseElementsAttr>(attr);
  if (auto resource = dyn_cast<DenseResourceElementsAttr>(attr)) {
    dense = DenseElementsAttr::getFromRawBuffer(resource.getType(),
                                                resource.getData());
  }
  if (!dense || !isa<FloatType>(dense.getElementType())) return {};
  ShapedType type = dense.getType();
  if (!type.hasStaticShape() || channelDim >= type.getRank()) return {};

  int64_t numChannels = type.getDimSize(channelDim);
  int64_t innerSize = 1;
  for (int64_t dim = channelDim + 1; dim < type.getRank(); ++dim) {
    innerSize *= type.getDimSize(dim);
  }
  SmallVector<APFloat> channelValues;
  channelValues.reserve(numChannels);
  int64_t index = 0;
  for (const APFloat& value : dense.getValues<APFloat>()) {
    int64_t channel = (index++ / innerSize) % numChannels;
    if (channel == static_cast<int64_t>(channelValues.size())) {
      channelValues.push_back(value);
    } else if (!value.bitwiseIsEqual(channelValues[channel])) {
      return {};
    }
  }
  return DenseElementsAttr::get(
      RankedTensorType::get({numChannels}, dense.getElementType()),
      ArrayRef<APFloat>(channelValues));
}

// Given a value, walk the use-def chain backwards to try to find a scalar SSA
// value, passing through ops that only splat/reshape a scalar as a dense
// tensor. Alternatively, find the vector that the value repeats along
// dimension `channelDim`; the caller checks that it can be broadcast to the
// weights.
FailureOr<OpFoldResult> findOriginalScalar(Value scaleVal, int64_t channelDim) {
  if (Value channelVector = findChannelVector(scaleVal, channelDim)) {
    return OpFoldResult(channelVector);
  }
  if (auto constantOp = scaleVal.getDefiningOp<arith::ConstantOp>()) {
    Attribute valueAttr = constantOp.getValue();
    auto denseAttr = dyn_cast<DenseElementsAttr>(valueAttr);
    if (!denseAttr || !denseAttr.isSplat()) {
      if (auto channelVector = findChannelVector(valueAttr, channelDim)) {
        return OpFoldResult(channelVector);
      }
    }
  }

  Value val = scaleVal;
  Operation* definingOp = nullptr;
  while (val.getDefiningOp() && isa<ShapedType>(val.getType())) {
    definingOp = val.getDefiningOp();

    // We hit a block argument
    if (!definingOp) break;

    if (!isa<linalg::BroadcastOp, tensor::ExpandShapeOp, tensor::SplatOp,
             arith::ConstantOp>(*definingOp))
      return failure();

    // For the supported ops, the input to traverse is always the first operand,
    // or else a constant op (with no operands) at which point we break.
    if (definingOp->getNumOperands() == 0) break;

    val = definingOp->getOperand(0);
  }

  // Case 1: we stopped at an SSA value that is already a scalar
  if (!isa<ShapedType>(val.getType())) return OpFoldResult(val);

  // Case 2: we stopped at an SSA value defined by a splatted arith.constant
  if (definingOp) {
    if (auto constantOp = dyn_cast<arith::ConstantOp>(definingOp)) {
      Attribute valueAttr = constantOp.getValue();
      if (DenseElementsAttr denseElementsAttr =
              dyn_cast<DenseElementsAttr>(valueAttr)) {
        if (denseElementsAttr.isSplat()) {
          return OpFoldResult(denseElementsAttr);
        }
      }
    }
  }

  // Case 3: the scale is itself a 1D tensor, as is the result it scales.
  // This is checked for broadcast compatibility by the caller.
  if (val == scaleVal && cast<ShapedType>(val.getType()).getRank() == 1) {
    return OpFoldResult(val);
  }

  return failure();
}

// If `op` has a preceding LinalgOp with a compatible structure, fuse `op`
// by multiplying or dividing it by the initializer and using that as the new
// initializer.
//
// In this routine, we support fusing only a scalar multiplication or division,
// though we also support constants that are broadcast, expand-shaped, or
// dense-splatted to match the `outs` shape.
template <typename OpTy>
LogicalResult fuseScaleOrDivIntoLinearOp(PatternRewriter& rewriter, OpTy op,
                                         DataFlowSolver& solver) {
  Operation* linearOp = nullptr;
  Value scaleVal;
  if (failed(findLinearOpAndOperand(op, linearOp, scaleVal))) return failure();

  if (isSecret(scaleVal, &solver)) {
    return failure();
  }

  Value weights;
  int64_t weightOperandIdx = -1;
  // The dimension of the weights that indexes the result's channels, and the
  // dimension of the result that does.
  int64_t matchDim = -1;
  int64_t resultChannelDim = -1;

  // Opt-in only specific ops where the `addend` can be fused into the
  // corresponding cleartext weights matrix.
  llvm::TypeSwitch<Operation*>(linearOp)
      .template Case<linalg::MatmulOp>([&](auto op) {
        weights = op.getOperand(1);
        weightOperandIdx = 1;
        matchDim = 1;
        resultChannelDim = 1;
      })
      .template Case<linalg::VecmatOp>([&](auto op) {
        weights = op.getOperand(1);
        weightOperandIdx = 1;
        matchDim = 1;
        resultChannelDim = 0;
      })
      .template Case<linalg::MatvecOp>([&](auto op) {
        weights = op.getOperand(0);
        weightOperandIdx = 0;
        matchDim = 0;
        resultChannelDim = 0;
      })
      .template Case<linalg::Conv2DNchwFchwOp, linalg::Conv1DNcwFcwOp>(
          [&](auto op) {
            weights = op.getOperand(1);
            weightOperandIdx = 1;
            matchDim = 0;
            resultChannelDim = 1;
          })
      .template Case<linalg::DepthwiseConv2DNchwChwOp>([&](auto op) {
        weights = op.getOperand(1);
        weightOperandIdx = 1;
        matchDim = 0;
        resultChannelDim = 1;
      })
      .template Case<linalg::Conv2DNhwcFhwcOp>([&](auto op) {
        weights = op.getOperand(1);
        weightOperandIdx = 1;
        matchDim = 0;
        resultChannelDim = 3;
      })
      .template Case<linalg::Conv2DNhwcHwcfOp>([&](auto op) {
        weights = op.getOperand(1);
        weightOperandIdx = 1;
        matchDim = 3;
        resultChannelDim = 3;
      })
      .template Case<linalg::Conv1DNwcWcfOp>([&](auto op) {
        weights = op.getOperand(1);
        weightOperandIdx = 1;
        matchDim = 2;
        resultChannelDim = 2;
      })
      .Default([](auto) {});

  if (!weights) return failure();
  if (isSecret(weights, &solver)) {
    return failure();
  }

  auto weightsType = cast<RankedTensorType>(weights.getType());

  // In this pattern, we support fusing only a scalar multiplication or
  // division. So the `scaleVal` may need to be traced back through broadcasts
  // until a dense constant or scalar SSA value is identified.
  FailureOr<OpFoldResult> maybeScaleOfr =
      findOriginalScalar(scaleVal, resultChannelDim);
  if (failed(maybeScaleOfr)) return failure();
  OpFoldResult scaleOfr = *maybeScaleOfr;

  if (auto origVal = dyn_cast<Value>(scaleOfr)) {
    moveSliceBefore(origVal.getDefiningOp(), linearOp);
  }
  moveSliceBefore(scaleVal.getDefiningOp(), linearOp);
  rewriter.setInsertionPoint(linearOp);

  // Next we need to materialize the scalar as a constant, with shape matching
  // the weights we want to fuse it to.

  Value newScaleVal;
  Value origVal;
  if (auto attr = dyn_cast<Attribute>(scaleOfr)) {
    auto denseAttr = cast<DenseElementsAttr>(attr);
    if (denseAttr.isSplat()) {
      auto newDenseAttr = DenseElementsAttr::get(
          weightsType, denseAttr.getSplatValue<Attribute>());
      auto newConstantOp =
          arith::ConstantOp::create(rewriter, linearOp->getLoc(), newDenseAttr);
      newScaleVal = newConstantOp.getResult();
    } else {
      origVal =
          arith::ConstantOp::create(rewriter, linearOp->getLoc(), denseAttr)
              .getResult();
    }
  } else {
    origVal = cast<Value>(scaleOfr);
  }
  if (!newScaleVal) {
    auto origType = cast<ShapedType>(origVal.getType());
    if (origType == weightsType) {
      newScaleVal = origVal;
    } else if (origType.getRank() == 1) {
      // The added type is not broadcast compatible with the weights tensor.
      if (weightsType.getDimSize(matchDim) != origType.getDimSize(0)) {
        return failure();
      }

      SmallVector<int64_t> addedDims;
      for (int i = 0; i < weightsType.getRank(); ++i) {
        if (i != matchDim) {
          addedDims.push_back(i);
        }
      }
      auto emptyOp = tensor::EmptyOp::create(rewriter, linearOp->getLoc(),
                                             weightsType.getShape(),
                                             weightsType.getElementType());
      auto broadcastOp =
          linalg::BroadcastOp::create(rewriter, linearOp->getLoc(), origVal,
                                      emptyOp.getResult(), addedDims);
      newScaleVal = broadcastOp.getResults()[0];
    } else {
      return failure();
    }
  }

  Value scaledWeights =
      rewriter.createOrFold<OpTy>(op.getLoc(), weights, newScaleVal);

  // The op accumulates into its initializer, so the initializer is part of the
  // result and must be scaled with it: s * (W x + b) = (s * W) x + s * b. An
  // empty initializer stands for zero and stays as it is.
  auto destStyleOp = cast<DestinationStyleOpInterface>(linearOp);
  Value previousOuts = destStyleOp.getDpsInitOperand(0)->get();
  Value scaledOuts = previousOuts;
  if (!previousOuts.getDefiningOp<tensor::EmptyOp>()) {
    scaledOuts =
        rewriter.createOrFold<OpTy>(op.getLoc(), previousOuts, scaleVal);
  }

  rewriter.modifyOpInPlace(linearOp, [&]() {
    linearOp->setOperand(weightOperandIdx, scaledWeights);
    destStyleOp.setDpsInitOperand(0, scaledOuts);
  });
  rewriter.replaceOp(op, linearOp->getResults());
  return success();
}

// If `op` has a preceding LinalgOp with a single `outs` initializer, fuse `op`
// by adding or subtracting it by the initializer and using that as the new
// initializer.
template <typename OpTy>
LogicalResult fuseAddOrSubIntoLinearOp(PatternRewriter& rewriter, OpTy op,
                                       DataFlowSolver& solver) {
  Operation* linearOp = nullptr;
  Value addend;
  if (failed(findLinearOpAndOperand(op, linearOp, addend))) return failure();

  if (isSecret(addend, &solver)) {
    return failure();
  }

  auto destStyleOp = dyn_cast<DestinationStyleOpInterface>(linearOp);
  if (!destStyleOp) return failure();
  if (!accumulatesIntoOuts(linearOp)) return failure();
  if (destStyleOp.getNumDpsInits() != 1) return failure();

  auto previousOuts = destStyleOp.getDpsInitOperand(0)->get();

  // The addend and output type must match by construction: they were originally
  // added or sub'ed together by `op` which is assumed to verify.
  assert(previousOuts.getType() == addend.getType() &&
         "mismatching types for fuseAddOrSubIntoLinearOp");

  moveSliceBefore(addend.getDefiningOp(), linearOp);
  rewriter.setInsertionPoint(linearOp);
  Value newOuts;
  if (previousOuts.getDefiningOp<tensor::EmptyOp>()) {
    if constexpr (std::is_same_v<OpTy, arith::SubFOp>) {
      newOuts = rewriter.createOrFold<arith::NegFOp>(op.getLoc(), addend);
    } else {
      newOuts = addend;
    }
  } else {
    newOuts = rewriter.createOrFold<OpTy>(op.getLoc(), previousOuts, addend);
  }

  rewriter.modifyOpInPlace(
      destStyleOp, [&]() { destStyleOp.setDpsInitOperand(0, newOuts); });
  rewriter.replaceOp(op, destStyleOp->getResults());
  return success();
}

// Returns the padded value if `value` is a `tensor.pad` with a zero padding
// value. Scaling a tensor commutes with such a pad.
Value getZeroPadSource(Value value) {
  auto pad = value.getDefiningOp<tensor::PadOp>();
  if (!pad) return nullptr;
  Value padValue = pad.getConstantPaddingValue();
  if (!padValue || !matchPattern(padValue, m_AnyZeroFloat())) return nullptr;
  return pad.getSource();
}

// Folds a scale of a linear op's input into its weights:
// `linear(W, c * x) = linear(W * c, x)`, where `c` is a scalar or a vector
// along the channel dimension of `x`. The scale may sit above a zero pad.
// The multiplication stays for its other users.
struct FuseInputScaleIntoLinearOp
    : public OpInterfaceRewritePattern<linalg::LinalgOp> {
  FuseInputScaleIntoLinearOp(MLIRContext* context, DataFlowSolver& solver)
      : OpInterfaceRewritePattern<linalg::LinalgOp>(context), solver(solver) {}

  LogicalResult matchAndRewrite(linalg::LinalgOp linearOp,
                                PatternRewriter& rewriter) const override {
    int64_t dataOperandIdx = -1;
    int64_t weightOperandIdx = -1;
    // The dimension of the data that indexes its channels, and the dimension
    // of the weights that does.
    int64_t dataChannelDim = -1;
    int64_t weightChannelDim = -1;
    auto set = [&](int64_t data, int64_t weight, int64_t dataDim,
                   int64_t weightDim) {
      dataOperandIdx = data;
      weightOperandIdx = weight;
      dataChannelDim = dataDim;
      weightChannelDim = weightDim;
    };
    llvm::TypeSwitch<Operation*>(linearOp.getOperation())
        .Case<linalg::MatmulOp>([&](auto) { set(0, 1, 1, 0); })
        .Case<linalg::VecmatOp>([&](auto) { set(0, 1, 0, 0); })
        .Case<linalg::MatvecOp>([&](auto) { set(1, 0, 0, 1); })
        .Case<linalg::Conv2DNchwFchwOp, linalg::Conv1DNcwFcwOp>(
            [&](auto) { set(0, 1, 1, 1); })
        .Case<linalg::DepthwiseConv2DNchwChwOp>([&](auto) { set(0, 1, 1, 0); })
        .Case<linalg::Conv2DNhwcFhwcOp>([&](auto) { set(0, 1, 3, 3); })
        .Case<linalg::Conv2DNhwcHwcfOp>([&](auto) { set(0, 1, 3, 2); })
        .Case<linalg::Conv1DNwcWcfOp>([&](auto) { set(0, 1, 2, 1); })
        .Default([](auto) {});
    if (dataOperandIdx < 0) return failure();

    Value data = linearOp->getOperand(dataOperandIdx);
    Value weights = linearOp->getOperand(weightOperandIdx);
    if (isSecret(weights, &solver)) return failure();

    Value padSource = getZeroPadSource(data);
    auto mul = (padSource ? padSource : data).getDefiningOp<arith::MulFOp>();
    if (!mul) return failure();
    Value unscaled;
    FailureOr<OpFoldResult> maybeScale = failure();
    for (bool scaleIsRhs : {true, false}) {
      Value scaleVal = scaleIsRhs ? mul.getRhs() : mul.getLhs();
      if (isSecret(scaleVal, &solver)) continue;
      maybeScale = findOriginalScalar(scaleVal, dataChannelDim);
      if (failed(maybeScale)) continue;
      unscaled = scaleIsRhs ? mul.getLhs() : mul.getRhs();
      break;
    }
    if (failed(maybeScale)) return failure();

    auto weightsType = cast<RankedTensorType>(weights.getType());
    Location loc = linearOp->getLoc();
    rewriter.setInsertionPoint(linearOp);
    Value weightScale;
    Value vector;
    if (auto attr = dyn_cast<Attribute>(*maybeScale)) {
      auto denseAttr = cast<DenseElementsAttr>(attr);
      if (denseAttr.isSplat()) {
        weightScale = arith::ConstantOp::create(
            rewriter, loc,
            DenseElementsAttr::get(weightsType,
                                   denseAttr.getSplatValue<Attribute>()));
      } else {
        vector = arith::ConstantOp::create(rewriter, loc, denseAttr);
      }
    } else {
      vector = cast<Value>(*maybeScale);
      // The vector has to be available at the linear op.
      Operation* def = vector.getDefiningOp();
      if (!def || !isa<arith::ConstantOp>(def)) return failure();
    }
    if (!weightScale) {
      auto vectorType = cast<ShapedType>(vector.getType());
      if (vectorType.getRank() != 1 ||
          vectorType.getDimSize(0) != weightsType.getDimSize(weightChannelDim))
        return failure();
      SmallVector<int64_t> addedDims;
      for (int64_t i = 0; i < weightsType.getRank(); ++i)
        if (i != weightChannelDim) addedDims.push_back(i);
      auto empty = tensor::EmptyOp::create(
          rewriter, loc, weightsType.getShape(), weightsType.getElementType());
      weightScale = linalg::BroadcastOp::create(rewriter, loc, vector,
                                                empty.getResult(), addedDims)
                        .getResults()[0];
    }
    Value scaledWeights =
        rewriter.createOrFold<arith::MulFOp>(loc, weights, weightScale);

    Value newData = unscaled;
    if (padSource) {
      auto pad = data.getDefiningOp<tensor::PadOp>();
      Operation* newPad = rewriter.clone(*pad);
      newPad->setOperand(0, unscaled);
      newData = newPad->getResult(0);
    }
    rewriter.modifyOpInPlace(linearOp, [&]() {
      linearOp->setOperand(dataOperandIdx, newData);
      linearOp->setOperand(weightOperandIdx, scaledWeights);
    });
    return success();
  }

 private:
  DataFlowSolver& solver;
};

struct FuseScaleIntoLinearOp : public OpRewritePattern<arith::MulFOp> {
  FuseScaleIntoLinearOp(MLIRContext* context, DataFlowSolver& solver)
      : OpRewritePattern<arith::MulFOp>(context), solver(solver) {}
  LogicalResult matchAndRewrite(arith::MulFOp op,
                                PatternRewriter& rewriter) const override {
    return fuseScaleOrDivIntoLinearOp(rewriter, op, solver);
  }

 private:
  DataFlowSolver& solver;
};

struct FuseDivIntoLinearOp : public OpRewritePattern<arith::DivFOp> {
  FuseDivIntoLinearOp(MLIRContext* context, DataFlowSolver& solver)
      : OpRewritePattern<arith::DivFOp>(context), solver(solver) {}
  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter& rewriter) const override {
    return fuseScaleOrDivIntoLinearOp(rewriter, op, solver);
  }

 private:
  DataFlowSolver& solver;
};

struct FuseAddIntoLinearOp : public OpRewritePattern<arith::AddFOp> {
  FuseAddIntoLinearOp(MLIRContext* context, DataFlowSolver& solver)
      : OpRewritePattern<arith::AddFOp>(context), solver(solver) {}
  LogicalResult matchAndRewrite(arith::AddFOp op,
                                PatternRewriter& rewriter) const override {
    return fuseAddOrSubIntoLinearOp(rewriter, op, solver);
  }

 private:
  DataFlowSolver& solver;
};

struct FuseSubIntoLinearOp : public OpRewritePattern<arith::SubFOp> {
  FuseSubIntoLinearOp(MLIRContext* context, DataFlowSolver& solver)
      : OpRewritePattern<arith::SubFOp>(context), solver(solver) {}
  LogicalResult matchAndRewrite(arith::SubFOp op,
                                PatternRewriter& rewriter) const override {
    return fuseAddOrSubIntoLinearOp(rewriter, op, solver);
  }

 private:
  DataFlowSolver& solver;
};

// Drops the secretness of a value when its operation is erased. An operation
// created later can be allocated where an erased one was, and its results
// would otherwise be reported with the secretness of the erased ones.
struct EraseSecretnessListener : public RewriterBase::Listener {
  explicit EraseSecretnessListener(DataFlowSolver& solver) : solver(solver) {}

  void notifyOperationErased(Operation* op) override {
    for (Value result : op->getResults()) solver.eraseState(result);
  }

 private:
  DataFlowSolver& solver;
};

}  // namespace

struct LinalgFuseLinearOps
    : public impl::LinalgFuseLinearOpsBase<LinalgFuseLinearOps> {
  void runOnOperation() override {
    MLIRContext* context = &getContext();
    auto module = getOperation();

    DataFlowSolver solver;
    dataflow::loadBaselineAnalyses(solver);
    solver.load<SecretnessAnalysis>();
    if (failed(solver.initializeAndRun(module))) {
      module->emitOpError() << "Failed to run SecretnessAnalysis.\n";
      return signalPassFailure();
    }

    RewritePatternSet patterns(context);
    patterns
        .add<FuseScaleIntoLinearOp, FuseDivIntoLinearOp, FuseAddIntoLinearOp,
             FuseSubIntoLinearOp, FuseInputScaleIntoLinearOp>(context, solver);

    EraseSecretnessListener listener(solver);
    GreedyRewriteConfig config;
    config.setListener(&listener);
    if (failed(applyPatternsGreedily(module, std::move(patterns), config))) {
      return signalPassFailure();
    }
  }
};

std::unique_ptr<Pass> createLinalgFuseLinearOpsPass() {
  return std::make_unique<LinalgFuseLinearOps>();
}

}  // namespace heir
}  // namespace mlir
