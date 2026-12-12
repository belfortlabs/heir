#include "lib/Transforms/ConvertToCiphertextSemantics/StridedPatterns.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "lib/Dialect/Kernel/IR/KernelOps.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "lib/Dialect/TensorExt/IR/TensorExtOps.h"
#include "lib/Transforms/ConvertToCiphertextSemantics/AssignLayout.h"
#include "lib/Transforms/ConvertToCiphertextSemantics/TypeConversion.h"
#include "lib/Transforms/LinearKernel/LinearOp.h"
#include "lib/Utils/AttributeUtils.h"
#include "lib/Utils/ContextAwareDialectConversion.h"
#include "lib/Utils/ContextAwareTypeConversion.h"
#include "lib/Utils/Layout/LinearSpec.h"
#include "lib/Utils/Layout/StridedLayout.h"
#include "lib/Utils/Utils.h"
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SetVector.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"        // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"        // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"           // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"            // from @llvm-project
#include "mlir/include/mlir/Transforms/RegionUtils.h"    // from @llvm-project

namespace mlir {
namespace heir {

namespace {

using tensor_ext::StridedLayoutAttr;

constexpr StringRef kLayoutAttrName =
    tensor_ext::TensorExtDialect::kLayoutAttrName;

// The largest lookup table from (output ciphertext, input ciphertext, used
// shift) to a diagonal's row that the packing loop may use.
constexpr int64_t kMaxRowTableSize = int64_t{1} << 26;

Value indexConstant(OpBuilder& b, Location loc, int64_t value) {
  return arith::ConstantIndexOp::create(b, loc, value);
}

// `row . ivs + constant` as an `index` value.
Value emitAffine(OpBuilder& b, Location loc, const std::vector<int64_t>& row,
                 int64_t constant, ValueRange ivs) {
  Value result = indexConstant(b, loc, constant);
  for (size_t loop = 0; loop < row.size(); ++loop) {
    if (row[loop] == 0) continue;
    Value term = ivs[loop];
    if (row[loop] != 1) {
      term =
          arith::MulIOp::create(b, loc, term, indexConstant(b, loc, row[loop]));
    }
    result = arith::AddIOp::create(b, loc, result, term);
  }
  return result;
}

// `value mod modulus` with a result in `[0, modulus)` for negative values.
Value emitFloorMod(OpBuilder& b, Location loc, Value value, int64_t modulus) {
  Value m = indexConstant(b, loc, modulus);
  Value rem = arith::RemSIOp::create(b, loc, value, m);
  return arith::RemSIOp::create(b, loc, arith::AddIOp::create(b, loc, rem, m),
                                m);
}

// True if `row . d + constant` can leave `[0, extent)` for `d` in the box.
bool canLeaveBounds(const std::vector<int64_t>& row, int64_t constant,
                    const std::vector<int64_t>& loops, int64_t extent) {
  int64_t lo = constant;
  int64_t hi = constant;
  for (size_t loop = 0; loop < row.size(); ++loop) {
    int64_t reach = row[loop] * (loops[loop] - 1);
    (reach < 0 ? lo : hi) += reach;
  }
  return lo < 0 || hi >= extent;
}

// Emits the diagonals of a transform as a `tensor<numKeys x numSlots>`: a
// loop nest over the iterations of the spec that adds each coefficient into
// its place. This mirrors `packDiagonals`.
FailureOr<Value> emitDiagonals(OpBuilder& b, Location loc,
                               const LinearOp& linear, const StridedLayout& in,
                               const StridedLayout& out,
                               ArrayRef<DiagonalKey> keys, Type elementType) {
  const LinearSpec& spec = linear.spec;
  ShiftRule rule = getShiftRule(in, out);
  int64_t numSlots = out.numSlots;
  int64_t numIn = in.numCiphertexts();
  int64_t numOut = rule.writeFollowsInput ? 1 : out.numCiphertexts();

  // The shifts the transform uses are few against the modulus, so the table
  // is indexed by the position of a shift among them: shiftIdOf[shift] is
  // that position, and rowOf[(ctOut * numIn + ctIn) * numShifts + shiftId]
  // is the diagonal's row.
  std::vector<int32_t> shiftIdOf(rule.modulus, -1);
  int64_t numShifts = 0;
  for (const DiagonalKey& key : keys) {
    if (shiftIdOf[key.shift] < 0) shiftIdOf[key.shift] = numShifts++;
  }
  // The product can exceed 64 bits for layouts with many ciphertexts.
  int64_t tableSize;
  if (llvm::MulOverflow(numOut, numIn, tableSize) ||
      llvm::MulOverflow(tableSize, numShifts, tableSize) ||
      tableSize > kMaxRowTableSize) {
    return emitError(loc) << "linear transform between " << numIn << " and "
                          << numOut << " ciphertexts with " << numShifts
                          << " shifts needs a diagonal lookup table of more "
                             "than "
                          << kMaxRowTableSize
                          << " entries, which is not supported";
  }
  std::vector<int32_t> rowOf(tableSize, -1);
  for (size_t row = 0; row < keys.size(); ++row) {
    rowOf[(keys[row].ctOut * numIn + keys[row].ctIn) * numShifts +
          shiftIdOf[keys[row].shift]] = row;
  }
  auto tableType = RankedTensorType::get({tableSize}, b.getI32Type());
  Value table = arith::ConstantOp::create(
      b, loc, DenseIntElementsAttr::get(tableType, ArrayRef<int32_t>(rowOf)));
  auto shiftTableType = RankedTensorType::get({rule.modulus}, b.getI32Type());
  Value shiftTable = arith::ConstantOp::create(
      b, loc,
      DenseIntElementsAttr::get(shiftTableType, ArrayRef<int32_t>(shiftIdOf)));

  auto diagonalsType = RankedTensorType::get(
      {static_cast<int64_t>(keys.size()), numSlots}, elementType);
  // Filled at run time: a constant of this size would be stored in the
  // compiled module once per transform.
  Value zeros = linalg::FillOp::create(
                    b, loc,
                    ValueRange{arith::ConstantOp::create(
                        b, loc, b.getZeroAttr(elementType))},
                    ValueRange{tensor::EmptyOp::create(
                        b, loc, diagonalsType.getShape(), elementType)})
                    .getResult(0);

  SmallVector<Value> lbs, ubs, steps;
  for (int64_t extent : spec.loops) {
    lbs.push_back(indexConstant(b, loc, 0));
    ubs.push_back(indexConstant(b, loc, extent));
    steps.push_back(indexConstant(b, loc, 1));
  }

  auto addTerm = [&](OpBuilder& b, Location loc, ValueRange ivs,
                     ArrayRef<Value> inIdx, Value diagonals) -> Value {
    SmallVector<Value> outIdx;
    for (size_t axis = 0; axis < spec.outMap.size(); ++axis) {
      outIdx.push_back(
          emitAffine(b, loc, spec.outMap[axis], spec.outOffset[axis], ivs));
    }
    Value inPos = emitStridedPosition(b, loc, in, inIdx);
    Value outPos = emitStridedPosition(b, loc, out, outIdx);
    Value slots = indexConstant(b, loc, numSlots);
    Value shift = emitFloorMod(
        b, loc, arith::SubIOp::create(b, loc, inPos, outPos), rule.modulus);
    Value ctIn = arith::DivSIOp::create(b, loc, inPos, slots);
    Value block = ctIn;
    Value slot;
    if (rule.writeFollowsInput) {
      slot = emitFloorMod(b, loc, arith::SubIOp::create(b, loc, inPos, shift),
                          numSlots);
    } else {
      Value ctOut = arith::DivSIOp::create(b, loc, outPos, slots);
      block = arith::AddIOp::create(
          b, loc,
          arith::MulIOp::create(b, loc, ctOut, indexConstant(b, loc, numIn)),
          ctIn);
      slot = arith::RemSIOp::create(b, loc, outPos, slots);
    }
    Value tableIndex = arith::AddIOp::create(
        b, loc,
        arith::MulIOp::create(b, loc, block, indexConstant(b, loc, numShifts)),
        arith::IndexCastOp::create(
            b, loc, b.getIndexType(),
            tensor::ExtractOp::create(b, loc, shiftTable, ValueRange{shift})));
    Value row = arith::IndexCastOp::create(
        b, loc, b.getIndexType(),
        tensor::ExtractOp::create(b, loc, table, ValueRange{tableIndex}));

    Value old =
        tensor::ExtractOp::create(b, loc, diagonals, ValueRange{row, slot});
    Value sum;
    if (linear.coefficient) {
      sum = makeAppropriatelyTypedAddOp(b, loc, old,
                                        linear.coefficient(b, loc, ivs))
                ->getResult(0);
    } else if (isa<FloatType>(elementType)) {
      sum = arith::AddFOp::create(
          b, loc, old,
          arith::ConstantOp::create(b, loc, b.getFloatAttr(elementType, 1.0)));
    } else {
      sum = arith::AddIOp::create(
          b, loc, old,
          arith::ConstantOp::create(b, loc, b.getIntegerAttr(elementType, 1)));
    }
    return tensor::InsertOp::create(b, loc, sum, diagonals,
                                    ValueRange{row, slot});
  };

  scf::LoopNest nest = scf::buildLoopNest(
      b, loc, lbs, ubs, steps, {zeros},
      [&](OpBuilder& b, Location loc, ValueRange ivs,
          ValueRange args) -> scf::ValueVector {
        SmallVector<Value> inIdx;
        Value inBounds;
        for (size_t axis = 0; axis < spec.inMap.size(); ++axis) {
          Value idx =
              emitAffine(b, loc, spec.inMap[axis], spec.inOffset[axis], ivs);
          inIdx.push_back(idx);
          if (!canLeaveBounds(spec.inMap[axis], spec.inOffset[axis], spec.loops,
                              spec.inShape[axis])) {
            continue;
          }
          Value check = arith::AndIOp::create(
              b, loc,
              arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, idx,
                                    indexConstant(b, loc, 0)),
              arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, idx,
                                    indexConstant(b, loc, spec.inShape[axis])));
          inBounds = inBounds
                         ? Value(arith::AndIOp::create(b, loc, inBounds, check))
                         : check;
        }
        if (!inBounds) return {addTerm(b, loc, ivs, inIdx, args[0])};
        // Reads outside the input are zero and contribute nothing.
        auto ifOp = scf::IfOp::create(
            b, loc, inBounds,
            [&](OpBuilder& b, Location loc) {
              scf::YieldOp::create(b, loc,
                                   addTerm(b, loc, ivs, inIdx, args[0]));
            },
            [&](OpBuilder& b, Location loc) {
              scf::YieldOp::create(b, loc, args[0]);
            });
        return {ifOp.getResult(0)};
      });
  return nest.results.front();
}

// Emits the diagonals of a transform in a private helper function and returns
// the result of a call to it. The call reads cleartext values only. Like the
// helpers that implement `tensor_ext.assign_layout`, it has the packing role,
// so that it is hoisted out of the secret region and can be moved to the
// preprocessing function.
FailureOr<Value> emitDiagonalsCall(
    OpBuilder& b, Location loc, const LinearOp& linear, const StridedLayout& in,
    const StridedLayout& out, ArrayRef<DiagonalKey> keys, Type elementType) {
  Operation* parent = b.getInsertionBlock()->getParentOp();
  auto module = parent->getParentOfType<ModuleOp>();
  auto entryFunc = dyn_cast<func::FuncOp>(parent);
  if (!entryFunc) entryFunc = parent->getParentOfType<func::FuncOp>();
  if (!module || !entryFunc) {
    return emitDiagonals(b, loc, linear, in, out, keys, elementType);
  }

  std::string name;
  for (int64_t suffix = 0;; ++suffix) {
    name = (entryFunc.getSymName() + "__pack_diagonals_" + Twine(suffix)).str();
    if (!SymbolTable::lookupSymbolIn(module, name)) break;
  }
  auto diagonalsType = RankedTensorType::get(
      {static_cast<int64_t>(keys.size()), out.numSlots}, elementType);
  OpBuilder moduleBuilder(module.getBody(), module.getBody()->begin());
  auto func = func::FuncOp::create(
      moduleBuilder, loc, name,
      FunctionType::get(b.getContext(), {}, {diagonalsType}));
  func.setPrivate();
  setInterfaceRole(
      func, kClientPackRole,
      b.getDictionaryAttr({b.getNamedAttr(
          kClientHelperFuncName, b.getStringAttr(entryFunc.getSymName()))}));

  Block* entry = func.addEntryBlock();
  OpBuilder body(entry, entry->end());
  FailureOr<Value> diagonals =
      emitDiagonals(body, loc, linear, in, out, keys, elementType);
  if (failed(diagonals)) {
    func.erase();
    return failure();
  }
  func::ReturnOp::create(body, loc, *diagonals);

  // The cleartext values the coefficients are read from become arguments.
  // A value the conversion is about to replace, such as an argument of the
  // function being converted, is defined in a block that is no longer part of
  // the IR.
  llvm::SetVector<Value> captures;
  func->walk([&](Operation* op) {
    for (Value operand : op->getOperands()) {
      Block* block = operand.getParentBlock();
      if (!block || !block->getParent() ||
          !func.getBody().isAncestor(block->getParent())) {
        captures.insert(operand);
      }
    }
  });
  SmallVector<Type> argTypes;
  for (Value capture : captures) {
    argTypes.push_back(capture.getType());
    replaceAllUsesInRegionWith(
        capture, entry->addArgument(capture.getType(), loc), func.getBody());
  }
  func.setFunctionType(
      FunctionType::get(b.getContext(), argTypes, {diagonalsType}));
  func->walk([](Operation* op) { markStridedConverted(op); });

  return func::CallOp::create(b, loc, func, captures.getArrayRef())
      .getResult(0);
}

// Emits the sum of `count` left rotations of every ciphertext of `value` by
// multiples of `stride`, for each `(stride, count)`, with a logarithmic number
// of rotations and additions per axis.
Value emitBoxSum(OpBuilder& b, Location loc, Value value,
                 ArrayRef<std::pair<int64_t, int64_t>> axes) {
  auto rotated = [&](Value v, int64_t shift) {
    Value amount =
        arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(shift));
    return Value(tensor_ext::RotateOp::create(b, loc, v.getType(), v, amount));
  };
  auto sum = [&](Value lhs, Value rhs) {
    return makeAppropriatelyTypedAddOp(b, loc, lhs, rhs)->getResult(0);
  };
  for (const auto& [stride, count] : axes) {
    // `window` is the sum of `width` rotations, `result` that of the first
    // `done` rotations.
    Value window = value;
    Value result;
    int64_t done = 0;
    for (int64_t width = 1; width <= count; width *= 2) {
      if (count & width) {
        result = result ? sum(result, rotated(window, done * stride)) : window;
        done += width;
      }
      if (2 * width <= count) {
        window = sum(window, rotated(window, width * stride));
      }
    }
    value = result;
  }
  return value;
}

// Emits the transform of `input`, a ciphertext-semantic tensor in layout
// `in`, into layout `out`.
FailureOr<Value> emitLinearTransform(OpBuilder& b, Location loc,
                                     const LinearOp& original,
                                     const StridedLayout& in,
                                     const StridedLayout& out, Value input,
                                     int64_t maxDiagonals,
                                     bool allowUnusedSlotValues = false) {
  Type elementType = cast<RankedTensorType>(input.getType()).getElementType();
  int64_t numSlots = out.numSlots;
  auto resultType =
      RankedTensorType::get({out.numCiphertexts(), numSlots}, elementType);

  // Sums of input elements and copies of result elements with unit
  // coefficients need no plaintext multiplication where they are boxes inside
  // one ciphertext.
  TransformPlan plan = planTransform(original.spec, !original.coefficient, in,
                                     out, allowUnusedSlotValues);
  LinearOp linear = original;
  linear.spec = plan.spec;
  const std::vector<DiagonalKey>& keys = plan.keys;
  if (!plan.sums.empty()) input = emitBoxSum(b, loc, input, plan.sums);
  // Left rotations by the negated strides.
  std::vector<std::pair<int64_t, int64_t>> copies;
  for (const auto& [stride, count] : plan.copies) {
    copies.emplace_back(-stride, count);
  }
  // The sums already are where the result's layout has them, and every
  // reader ignores the partial sums in the other slots.
  if (plan.skipDiagonals) {
    if (out.numCiphertexts() == in.numCiphertexts()) return input;
    return Value(tensor::ExtractSliceOp::create(
        b, loc, resultType, input,
        ArrayRef<OpFoldResult>{b.getIndexAttr(0), b.getIndexAttr(0)},
        ArrayRef<OpFoldResult>{b.getIndexAttr(out.numCiphertexts()),
                               b.getIndexAttr(numSlots)},
        ArrayRef<OpFoldResult>{b.getIndexAttr(1), b.getIndexAttr(1)}));
  }
  if (keys.empty()) {
    return Value(arith::ConstantOp::create(b, loc, b.getZeroAttr(resultType)));
  }
  if (static_cast<int64_t>(keys.size()) > maxDiagonals) {
    return emitError(loc) << "linear transform needs " << keys.size()
                          << " diagonals, more than the limit of "
                          << maxDiagonals << "; input layout "
                          << StridedLayoutAttr::getFromStridedLayout(
                                 b.getContext(), in)
                          << ", output layout "
                          << StridedLayoutAttr::getFromStridedLayout(
                                 b.getContext(), out);
  }

  FailureOr<Value> diagonals =
      emitDiagonalsCall(b, loc, linear, in, out, keys, elementType);
  if (failed(diagonals)) return failure();

  SmallVector<int64_t> outputCiphertexts, inputCiphertexts, shifts;
  for (const DiagonalKey& key : keys) {
    outputCiphertexts.push_back(key.ctOut);
    inputCiphertexts.push_back(key.ctIn);
    shifts.push_back(key.shift);
  }
  Value result = kernel::BlockLinearTransformOp::create(
      b, loc, resultType, input, *diagonals, outputCiphertexts,
      inputCiphertexts, shifts);
  if (!copies.empty()) result = emitBoxSum(b, loc, result, copies);

  // With a periodic output every term was written to one copy of its output
  // element: the copy the shift leads to when the input's period is at least
  // as long, and the first copy otherwise. Summing the rotations by multiples
  // of the period completes all copies.
  if (out.period != 0) {
    int64_t copies = numSlots / out.period;
    if (copies * out.period != numSlots || (copies & (copies - 1)) != 0) {
      return emitError(loc)
             << "output period " << out.period << " must divide the slot count "
             << numSlots << " into a power of two";
    }
    for (int64_t step = 1; step < copies; step *= 2) {
      // The shift has the type the transform's own rotations use, so that
      // rotations can be merged.
      Value shift = arith::ConstantOp::create(
          b, loc, b.getI64IntegerAttr(step * out.period));
      Value rotated =
          tensor_ext::RotateOp::create(b, loc, result.getType(), result, shift);
      result =
          makeAppropriatelyTypedAddOp(b, loc, result, rotated)->getResult(0);
    }
  }
  return result;
}

class StridedPattern : public ContextAwareConversionPattern {
 public:
  StridedPattern(const ContextAwareTypeConverter& converter,
                 MLIRContext* context, int64_t maxDiagonals,
                 std::shared_ptr<bool> transformFailed)
      : ContextAwareConversionPattern(converter,
                                      RewritePattern::MatchAnyOpTypeTag(),
                                      /*benefit=*/2, context),
        maxDiagonals(maxDiagonals),
        transformFailed(std::move(transformFailed)) {}

 protected:
  // Emits a transform with `emitLinearTransform` and records a failure. The
  // error fails the pass, so the patterns decline every later operation:
  // planning the transforms of a model that is too large takes minutes each.
  template <typename... Args>
  FailureOr<Value> transform(Args&&... args) const {
    FailureOr<Value> result = emitLinearTransform(std::forward<Args>(args)...);
    if (failed(result)) *transformFailed = true;
    return result;
  }

  bool hasFailed() const { return *transformFailed; }

  static std::optional<StridedLayout> asLayout(Attribute attr) {
    auto strided = dyn_cast_or_null<StridedLayoutAttr>(attr);
    if (!strided) return std::nullopt;
    return strided.getStridedLayout();
  }

  // The layout of an already converted value. The original operands of an
  // operation cannot be asked: they may belong to a region that the
  // conversion has already replaced.
  std::optional<StridedLayout> layoutOf(Value converted) const {
    FailureOr<Attribute> attr =
        getTypeConverter()->getContextualAttr(converted);
    if (failed(attr)) return std::nullopt;
    return asLayout(*attr);
  }

  std::optional<StridedLayout> resultLayout(Operation* op) const {
    return asLayout(op->getAttr(kLayoutAttrName));
  }

  // A value whose layout describes a tensor of another shape is a padded
  // view of that tensor: it is the same ciphertexts. `original` is the value
  // before the conversion, which still has the type of the tensor.
  bool isView(Value original, const StridedLayout& layout) const {
    return cast<RankedTensorType>(original.getType()).getShape() !=
           ArrayRef<int64_t>(layout.shape);
  }

  // Replaces `op` by `result`, which gets the layout `op` had, and marks the
  // operations created since `before` as converted.
  void finish(Operation* op, Value result, Operation* before,
              ContextAwareConversionPatternRewriter& rewriter) const {
    Attribute layout = op->getAttr(kLayoutAttrName);
    Operation* created =
        before ? before->getNextNode() : &op->getBlock()->front();
    for (; created != op; created = created->getNextNode()) {
      created->walk([](Operation* nested) { markStridedConverted(nested); });
    }
    if (Operation* def = result.getDefiningOp();
        def && def->getNumResults() == 1) {
      def->setAttr(kLayoutAttrName, layout);
    }
    rewriter.replaceOp(op, result);
  }

  int64_t maxDiagonals;

 private:
  // Shared by the patterns of one conversion.
  std::shared_ptr<bool> transformFailed;
};

// Operations on one secret tensor: linalg operations, pads, reshapes and
// slices.
//
// If the result's layout is the operand's layout seen through the operation
// (a folded pad, or a reshape, slice or transpose that stays strided), no
// element moves and the result is the operand's ciphertexts. Otherwise the
// operation is one linear transform.
struct ConvertStridedTensorOp : public StridedPattern {
  using StridedPattern::StridedPattern;

  bool isRelabel(Operation* op, ArrayRef<Value> operands,
                 const StridedLayout& out) const {
    if (isView(op->getResult(0), out)) return true;
    std::optional<StridedLayout> in = layoutOf(operands[0]);
    // A reader of a padded view folds the pad and is a linear transform.
    if (!in || isView(op->getOperand(0), *in)) return false;
    std::optional<StridedLayout> relabeled = relabeledLayout(op, *in);
    return relabeled && *relabeled == out;
  }

  LogicalResult matchAndRewrite(
      Operation* op, ArrayRef<Value> operands,
      ContextAwareConversionPatternRewriter& rewriter) const override {
    if (hasFailed()) return failure();
    if (!isa<tensor::PadOp, tensor::CollapseShapeOp, tensor::ExpandShapeOp,
             tensor::ExtractSliceOp>(op) &&
        !isa<linalg::LinalgOp>(op)) {
      return failure();
    }
    std::optional<StridedLayout> out = resultLayout(op);
    if (!out) return failure();

    if (isRelabel(op, operands, *out)) {
      // The result sits in the operand's slots. A slice may end in an earlier
      // ciphertext than the operand does; it is then the leading ciphertexts.
      Value source = operands[0];
      auto sourceType = cast<RankedTensorType>(source.getType());
      if (int64_t numOut = out->numCiphertexts();
          !isView(op->getResult(0), *out) &&
          numOut < sourceType.getDimSize(0)) {
        int64_t numSlots = sourceType.getDimSize(1);
        source = tensor::ExtractSliceOp::create(
            rewriter, op->getLoc(),
            RankedTensorType::get({numOut, numSlots},
                                  sourceType.getElementType()),
            source,
            ArrayRef<OpFoldResult>{rewriter.getIndexAttr(0),
                                   rewriter.getIndexAttr(0)},
            ArrayRef<OpFoldResult>{rewriter.getIndexAttr(numOut),
                                   rewriter.getIndexAttr(numSlots)},
            ArrayRef<OpFoldResult>{rewriter.getIndexAttr(1),
                                   rewriter.getIndexAttr(1)});
      }
      // A cast to the same type carries the new layout for the users; it is
      // folded away after the conversion.
      auto castOp = UnrealizedConversionCastOp::create(
          rewriter, op->getLoc(), source.getType(), source);
      castOp->setAttr(kLayoutAttrName, op->getAttr(kLayoutAttrName));
      markStridedConverted(castOp);
      rewriter.replaceOp(op, castOp.getResult(0));
      return success();
    }

    unsigned numInputs = 1;
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
      numInputs = linalgOp.getNumDpsInputs();
    }
    std::optional<LinearOp> linear;
    unsigned secretOperand = 0;
    // The operand's converted value is the source's ciphertexts and carries
    // the source's layout, also when a pad was folded into this operation.
    std::optional<StridedLayout> in;
    for (; secretOperand < numInputs; ++secretOperand) {
      in = layoutOf(operands[secretOperand]);
      if (!in) continue;
      linear = matchLinearOp(op, secretOperand,
                             isView(op->getOperand(secretOperand), *in));
      break;
    }
    if (!linear || !in) return failure();
    // A padded view carries the layout of the tensor that was padded, and is
    // only meaningful to an operation that folds the pad. If something that
    // `resolveView` does not follow sits between the two, the layout no
    // longer describes the tensor this operation reads.
    if (ArrayRef<int64_t>(in->shape) !=
        cast<RankedTensorType>(linear->source.getType()).getShape()) {
      return op->emitOpError()
             << "reads a tensor of type " << linear->source.getType()
             << " whose layout is for another shape; a padded view must be "
                "read directly by the operation that folds the pad";
    }

    Operation* before = op->getPrevNode();
    rewriter.setInsertionPoint(op);
    FailureOr<Value> result = transform(
        rewriter, op->getLoc(), *linear, *in, *out, operands[secretOperand],
        maxDiagonals, isOnlyReadLinearly(op->getResult(0)));
    if (failed(result)) return failure();
    Value value = *result;
    if (linear->init) {
      unsigned initNumber =
          cast<linalg::LinalgOp>(op).getDpsInitOperand(0)->getOperandNumber();
      value = makeAppropriatelyTypedAddOp(rewriter, op->getLoc(), value,
                                          operands[initNumber])
                  ->getResult(0);
    }
    finish(op, value, before, rewriter);
    return success();
  }
};

// An insertion is the inserted tensor moved into its box, plus the tensor
// inserted into with the box cleared. Clearing is skipped when the box is
// known to be zero already, which is the case for the chains of insertions
// that a concatenation decomposes into. Nothing moves when the inserted
// tensor already has the layout of its box, which is how a cleartext tensor
// arrives.
struct ConvertStridedInsertSlice : public StridedPattern {
  using StridedPattern::StridedPattern;

  LogicalResult matchAndRewrite(
      Operation* op, ArrayRef<Value> operands,
      ContextAwareConversionPatternRewriter& rewriter) const override {
    if (hasFailed()) return failure();
    auto insert = dyn_cast<tensor::InsertSliceOp>(op);
    if (!insert) return failure();
    std::optional<StridedLayout> out = resultLayout(op);
    std::optional<StridedLayout> in = layoutOf(operands[0]);
    std::optional<LinearOp> linear = matchLinearOp(op, 0);
    if (!out || !in || !linear) return failure();

    Operation* before = op->getPrevNode();
    rewriter.setInsertionPoint(op);
    Location loc = op->getLoc();
    Value result;
    std::optional<StridedLayout> box = insertedSourceLayout(insert, *out);
    if (box) box->normalize();
    if (box == in && in->numCiphertexts() == out->numCiphertexts()) {
      // The inserted tensor already has its values in the result's slots.
      // With a different number of ciphertexts the linear transform below
      // moves the rows, so that the rows it does not write are the zero rows
      // of a transform's result, which the later passes encrypt trivially.
      result = operands[0];
    } else {
      FailureOr<Value> moved = transform(rewriter, loc, *linear, *in, *out,
                                         operands[0], maxDiagonals);
      if (failed(moved)) return failure();
      result = *moved;
    }

    if (!isZeroTensor(insert.getDest())) {
      Value kept = operands[1];
      if (!isZeroWhereInserted(insert)) {
        FailureOr<Value> cleared =
            transform(rewriter, loc, *matchLinearOp(op, 1), *out, *out,
                      operands[1], maxDiagonals);
        if (failed(cleared)) return failure();
        kept = *cleared;
      }
      result = makeAppropriatelyTypedAddOp(rewriter, loc, result, kept)
                   ->getResult(0);
    }
    if (result == operands[0]) {
      // A cast to the same type carries the new layout for the users; it is
      // folded away after the conversion.
      auto castOp = UnrealizedConversionCastOp::create(
          rewriter, loc, result.getType(), result);
      castOp->setAttr(kLayoutAttrName, op->getAttr(kLayoutAttrName));
      markStridedConverted(castOp);
      rewriter.replaceOp(op, castOp.getResult(0));
      return success();
    }
    finish(op, result, before, rewriter);
    return success();
  }
};

struct ConvertStridedConvertLayout : public StridedPattern {
  using StridedPattern::StridedPattern;

  LogicalResult matchAndRewrite(
      Operation* op, ArrayRef<Value> operands,
      ContextAwareConversionPatternRewriter& rewriter) const override {
    if (hasFailed()) return failure();
    auto convert = dyn_cast<tensor_ext::ConvertLayoutOp>(op);
    if (!convert) return failure();
    auto from = dyn_cast<StridedLayoutAttr>(convert.getFromLayout());
    auto to = dyn_cast<StridedLayoutAttr>(convert.getToLayout());
    if (!from || !to) return failure();

    Operation* before = op->getPrevNode();
    rewriter.setInsertionPoint(op);
    FailureOr<Value> result =
        transform(rewriter, op->getLoc(), identityLinearOp(convert.getValue()),
                  from.getStridedLayout(), to.getStridedLayout(), operands[0],
                  maxDiagonals);
    if (failed(result)) return failure();
    op->setAttr(kLayoutAttrName, to);
    finish(op, *result, before, rewriter);
    return success();
  }
};

}  // namespace

void markStridedConverted(Operation* op) {
  op->setAttr("tensor_ext.layout_materialized",
              UnitAttr::get(op->getContext()));
}

void populateStridedLayoutPatterns(RewritePatternSet& patterns,
                                   const ContextAwareTypeConverter& converter,
                                   MLIRContext* context, int64_t maxDiagonals) {
  auto transformFailed = std::make_shared<bool>(false);
  patterns.add<ConvertStridedTensorOp, ConvertStridedInsertSlice,
               ConvertStridedConvertLayout>(converter, context, maxDiagonals,
                                            transformFailed);
}

}  // namespace heir
}  // namespace mlir
