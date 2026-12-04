#include "lib/Transforms/ConvertToCiphertextSemantics/AssignLayout.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "lib/Dialect/TensorExt/IR/TensorExtAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtOps.h"
#include "lib/Transforms/ConvertToCiphertextSemantics/TypeConversion.h"
#include "lib/Utils/Layout/Codegen.h"
#include "lib/Utils/Layout/InsertIntoZeros.h"
#include "lib/Utils/Layout/IslConversion.h"
#include "lib/Utils/Layout/Utils.h"
#include "llvm/include/llvm/ADT/BitVector.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/DenseMap.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/DynamicAPInt.h"       // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"        // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVectorExtras.h"  // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"          // from @llvm-project
#include "llvm/include/llvm/Support/raw_ostream.h"    // from @llvm-project
#include "mlir/include/mlir/Analysis/FlatLinearValueConstraints.h"  // from @llvm-project
#include "mlir/include/mlir/Analysis/Presburger/IntegerRelation.h"  // from @llvm-project
#include "mlir/include/mlir/Analysis/Presburger/PresburgerSpace.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/SCF/IR/SCF.h"        // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/StructuredOpsUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AsmState.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributeInterfaces.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/DialectResourceBlobManager.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"       // from @llvm-project
#include "mlir/include/mlir/IR/Matchers.h"       // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"      // from @llvm-project
#include "mlir/include/mlir/IR/TypeUtilities.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"          // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"     // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"      // from @llvm-project

#define DEBUG_TYPE "convert-to-ciphertext-semantics"

namespace mlir {
namespace heir {

using ::mlir::presburger::IntegerRelation;
using tensor_ext::LayoutAttr;

static std::string printRelation(const IntegerRelation& rel) {
  std::string str;
  llvm::raw_string_ostream os(str);
  rel.print(os);
  return str;
}

static FailureOr<Value> implementUnpackOpStep(
    Value input, LayoutAttr layout, Type targetType,
    ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback) {
  IntegerRelation rel = layout.getIntegerRelation();
  LLVM_DEBUG(llvm::dbgs() << "implementUnpackOpStep with layout: " << layout
                          << " targetType: " << targetType << "\n");

  RankedTensorType unpackedTensorType = dyn_cast<RankedTensorType>(targetType);

  // Restrict the layout relation's domain bounds to the valid elements
  // [0, dimSize - 1] of targetType. This has to happen before any use of `rel`
  // below, including the single-element shortcut: that shortcut samples an
  // arbitrary point from the relation's range, and with an unrestricted domain
  // the sample can be the slot belonging to a different element.
  if (unpackedTensorType) {
    for (unsigned i = 0; i < unpackedTensorType.getRank(); ++i) {
      if (unpackedTensorType.isDynamicDim(i)) continue;
      rel.addBound(presburger::BoundType::UB,
                   rel.getVarKindOffset(presburger::VarKind::Domain) + i,
                   unpackedTensorType.getDimSize(i) - 1);
    }
  }

  bool isSingleElementTensor = unpackedTensorType &&
                               unpackedTensorType.hasStaticShape() &&
                               unpackedTensorType.getNumElements() == 1;
  bool isScalar = !unpackedTensorType;

  if (isScalar || isSingleElementTensor) {
    // Extract the lone element from any slot in the mapping.
    std::vector<int64_t> point = anyRangePoint(rel);
    if (point.empty()) {
      return builder.emitError()
             << "Failed to find any point in the range of relation "
             << printRelation(rel);
    }

    SmallVector<Value> indices;
    for (int64_t idx : point) {
      indices.push_back(arith::ConstantIndexOp::create(builder, idx));
    }
    auto extractOp = tensor::ExtractOp::create(builder, input, indices);
    createdOpCallback(extractOp);

    if (isScalar) {
      return extractOp.getResult();
    }

    // isSingleElementTensor -> wrap back into single-element tensor.
    auto fromElementsOp = tensor::FromElementsOp::create(
        builder, unpackedTensorType, ValueRange{extractOp.getResult()});
    createdOpCallback(fromElementsOp);
    return fromElementsOp.getResult();
  }

  SmallVector<int> domainSchedule;
  for (unsigned i = 0; i < rel.getNumDomainVars(); ++i) {
    domainSchedule.push_back(i);
  }

  MLIRLoopNestGenerator generator(builder);
  auto loopNestCstr = generateLoopNestAsCStr(rel, domainSchedule);
  if (failed(loopNestCstr)) {
    return builder.emitError() << "Failed to generate loop nest for relation "
                               << printRelation(rel);
  }
  LLVM_DEBUG(llvm::dbgs() << "Generating loop nest assignment for relation "
                          << loopNestCstr.value() << "\n");

  TypedValue<RankedTensorType> ciphertextTensor =
      cast<TypedValue<RankedTensorType>>(input);
  RankedTensorType dataSemanticType = unpackedTensorType;

  auto dataTensor = cast<TypedValue<RankedTensorType>>(
      mlir::arith::ConstantOp::create(builder,
                                      builder.getZeroAttr(dataSemanticType))
          .getResult());
  auto loop = generator.generateForLoop(
      rel, {dataTensor},
      [&](mlir::OpBuilder& builder, Location loc, ValueRange exprs,
          ValueRange iterArgs) {
        SmallVector<Value> extractIndices;
        for (Value idx : exprs.drop_front(dataSemanticType.getRank())) {
          extractIndices.push_back(arith::IndexCastOp::create(
              builder, loc, builder.getIndexType(), idx));
        }
        // Extract from ciphertext and insert into dataTensor
        auto extracted = tensor::ExtractOp::create(
            builder, loc, ciphertextTensor, extractIndices);
        SmallVector<Value> insertIndices;
        for (Value idx :
             exprs.drop_back(ciphertextTensor.getType().getRank())) {
          insertIndices.push_back(arith::IndexCastOp::create(
              builder, loc, builder.getIndexType(), idx));
        }
        auto inserted = tensor::InsertOp::create(builder, loc, extracted,
                                                 iterArgs[0], insertIndices);
        return scf::ValueVector({inserted});
      },
      domainSchedule,
      /*reverse=*/true);
  if (failed(loop)) {
    return builder.emitError() << "Failed to generate loop nest for relation "
                               << printRelation(rel);
  }
  createdOpCallback(loop.value());
  return loop.value().getResults()[0];
}

static FailureOr<Value> implementAssignLayoutPermutation(
    Value input, DenseIntElementsAttr permutation, Type targetTypeTy,
    ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback) {
  auto tensorType = dyn_cast<RankedTensorType>(input.getType());
  if (!tensorType)
    return builder.emitError() << "Permutation layout requires tensor input";

  if (tensorType.getRank() > 2)
    return builder.emitError() << "Arbitrary permutation layout only "
                                  "supports up to 2D tensors for now";

  RankedTensorType targetType = cast<RankedTensorType>(targetTypeTy);
  auto zeroCtxt = arith::ConstantOp::create(builder, targetType,
                                            builder.getZeroAttr(targetType));
  createdOpCallback(zeroCtxt);
  Value result = zeroCtxt.getResult();

  int64_t ctBound = (tensorType.getRank() == 2) ? tensorType.getDimSize(0) : 1;
  int64_t srcSlotBound = tensorType.getDimSize(tensorType.getRank() - 1);
  int64_t dstSlotBound = targetType.getDimSize(targetType.getRank() - 1);

  for (auto it = permutation.value_begin<APInt>();
       it != permutation.value_end<APInt>();) {
    int64_t srcCt = (*it++).getSExtValue();
    int64_t srcSlot = (*it++).getSExtValue();
    int64_t dstCt = (*it++).getSExtValue();
    int64_t dstSlot = (*it++).getSExtValue();

    if (srcCt >= ctBound || srcSlot >= srcSlotBound || dstCt >= ctBound ||
        dstSlot >= dstSlotBound) {
      return builder.emitError()
             << "Permutation index out of bounds: " << "src_ct=" << srcCt
             << ", src_slot=" << srcSlot << " (input bounds: ct < " << ctBound
             << ", slot < " << srcSlotBound << "); " << "dst_ct=" << dstCt
             << ", dst_slot=" << dstSlot << " (target bounds: ct < " << ctBound
             << ", slot < " << dstSlotBound << ")";
    }

    SmallVector<Value> extractIndices;

    if (tensorType.getRank() == 2) {
      auto srcCtIdxOp = arith::ConstantIndexOp::create(builder, srcCt);
      createdOpCallback(srcCtIdxOp);
      Value srcCtIdx = srcCtIdxOp.getResult();
      extractIndices.push_back(srcCtIdx);
    }
    auto srcSlotIdxOp = arith::ConstantIndexOp::create(builder, srcSlot);
    createdOpCallback(srcSlotIdxOp);
    extractIndices.push_back(srcSlotIdxOp.getResult());
    auto extracted = tensor::ExtractOp::create(builder, input, extractIndices);
    createdOpCallback(extracted);

    auto dstCtIdxOp = arith::ConstantIndexOp::create(builder, dstCt);
    createdOpCallback(dstCtIdxOp);
    auto dstSlotIdxOp = arith::ConstantIndexOp::create(builder, dstSlot);
    createdOpCallback(dstSlotIdxOp);
    auto insertOp = tensor::InsertOp::create(
        builder, extracted.getResult(), result,
        ValueRange{dstCtIdxOp.getResult(), dstSlotIdxOp.getResult()});
    createdOpCallback(insertOp);

    result = insertOp.getResult();
  }

  return result;
}

static FailureOr<Type> getIntermediateTargetType(
    Type elementType, LayoutAttr layout, ImplicitLocOpBuilder& builder) {
  presburger::IntegerRelation rel = layout.getIntegerRelation();
  unsigned numRangeVars = rel.getNumRangeVars();
  SmallVector<int64_t> targetShape;
  for (unsigned j = 0; j < numRangeVars; ++j) {
    auto ub = rel.getConstantBound64(
        presburger::BoundType::UB,
        rel.getVarKindOffset(presburger::VarKind::Range) + j);
    if (!ub.has_value()) {
      return builder.emitError() << "Unbounded range variable in relation";
    }
    targetShape.push_back(ub.value() + 1);
  }
  return RankedTensorType::get(targetShape, elementType);
}

static FailureOr<Value> implementCyclicAssignLayoutStep(
    Value input, RankedTensorType inputType, RankedTensorType targetType,
    ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback) {
  auto zeroOp = arith::ConstantOp::create(builder, targetType,
                                          builder.getZeroAttr(targetType));
  createdOpCallback(zeroOp);
  Value targetTensor = zeroOp.getResult();

  int64_t numSlots = targetType.getShape().back();
  int64_t numCts = (targetType.getRank() == 2) ? targetType.getDimSize(0) : 1;
  int64_t totalSlots = numCts * numSlots;

  Value c0 = arith::ConstantIndexOp::create(builder, 0);
  Value c1 = arith::ConstantIndexOp::create(builder, 1);
  Value cTotalSlots = arith::ConstantIndexOp::create(builder, totalSlots);
  Value cNumSlots = arith::ConstantIndexOp::create(builder, numSlots);

  SmallVector<Value> dimSizes =
      llvm::map_to_vector(inputType.getShape(), [&](int64_t dim) -> Value {
        return arith::ConstantIndexOp::create(builder, dim);
      });

  auto loop = scf::ForOp::create(
      builder, c0, cTotalSlots, c1, ValueRange{targetTensor},
      [&](OpBuilder& b, Location loc, Value k, ValueRange iterArgs) {
        ImplicitLocOpBuilder ib(loc, b);

        SmallVector<Value> extractIndices =
            llvm::map_to_vector(dimSizes, [&](Value dimSize) -> Value {
              return arith::RemSIOp::create(ib, k, dimSize);
            });

        Value extracted = tensor::ExtractOp::create(ib, input, extractIndices);

        SmallVector<Value> insertIndices;
        if (targetType.getRank() == 2) {
          if (numCts == 1) {
            insertIndices.push_back(c0);
            insertIndices.push_back(k);
          } else {
            insertIndices.push_back(arith::DivSIOp::create(ib, k, cNumSlots));
            insertIndices.push_back(arith::RemSIOp::create(ib, k, cNumSlots));
          }
        } else {
          insertIndices.push_back(k);
        }

        Value inserted =
            tensor::InsertOp::create(ib, extracted, iterArgs[0], insertIndices);
        scf::YieldOp::create(ib, ValueRange{inserted});
      });
  createdOpCallback(loop);
  return loop.getResult(0);
}

// A dense resource constant whose raw bytes the folding path can repack.
static bool isFoldableResourceConstant(Value input) {
  auto cstOp = dyn_cast_or_null<arith::ConstantOp>(input.getDefiningOp());
  if (!cstOp) return false;
  auto resourceAttr = dyn_cast<DenseResourceElementsAttr>(cstOp.getValue());
  Type elementType = getElementTypeOrSelf(input.getType());
  return resourceAttr && !resourceAttr.getData().empty() &&
         elementType.isIntOrFloat() &&
         elementType.getIntOrFloatBitWidth() % 8 == 0;
}

// Whether implementAssignLayoutStep folds `input` into a packed constant
// without checking the size of the layout relation.
static bool foldsRegardlessOfSize(Value input, CodegenStrategy strategy) {
  if (!isa<RankedTensorType>(input.getType())) return false;
  bool isResourceConstant = isFoldableResourceConstant(input);
  if (strategy == CodegenStrategy::AUTO) return isResourceConstant;
  DenseElementsAttr constantAttr;
  return strategy == CodegenStrategy::FOLD_WHEN_POSSIBLE &&
         (isResourceConstant || matchPattern(input, m_Constant(&constantAttr)));
}

// Folds a constant into the nonzero rows of its 2-D packed form (see
// getSparsePackedRows). A row buffer is allocated when a point first reaches
// the row, so the rows that the layout leaves empty cost nothing
static FailureOr<Value> foldSparseRows(
    ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback,
    RankedTensorType targetType, const presburger::IntegerRelation& rel,
    ArrayRef<presburger::IntegerRelation> stages, ArrayRef<char> srcRaw,
    ArrayRef<int64_t> srcStrides, unsigned byteWidth, bool srcIsSplat,
    DenseResourceElementsAttr resourceAttr) {
  int64_t numRows = targetType.getDimSize(0);
  int64_t rowLength = targetType.getDimSize(1);
  size_t rowBytes = static_cast<size_t>(rowLength) * byteWidth;

  llvm::DenseMap<int64_t, unsigned> bufferOfRow;
  std::vector<std::vector<char>> buffers;
  std::vector<std::vector<bool>> written;
  int64_t conflictingSlot = -1;
  auto packPoint = [&](ArrayRef<int64_t> domainPoint,
                       ArrayRef<int64_t> rangePoint) {
    int64_t row = rangePoint[0];
    int64_t col = rangePoint[1];
    if (row < 0 || row >= numRows || col < 0 || col >= rowLength) return;
    auto [it, inserted] = bufferOfRow.try_emplace(row, buffers.size());
    if (inserted) {
      buffers.emplace_back(rowBytes, 0);
      if (!srcIsSplat) written.emplace_back(rowLength, false);
    }
    int64_t srcFlat = 0;
    if (!srcIsSplat) {
      for (size_t i = 0; i < domainPoint.size(); ++i)
        srcFlat += domainPoint[i] * srcStrides[i];
    }
    char* dst =
        buffers[it->second].data() + static_cast<size_t>(col) * byteWidth;
    const char* src = srcRaw.data() + static_cast<size_t>(srcFlat) * byteWidth;
    if (!srcIsSplat) {
      std::vector<bool>::reference isWritten = written[it->second][col];
      if (isWritten && std::memcmp(dst, src, byteWidth) != 0) {
        if (conflictingSlot < 0) conflictingSlot = row * rowLength + col;
        return;
      }
      isWritten = true;
    }
    std::memcpy(dst, src, byteWidth);
  };
  if (failed(forEachComposedRelationPoint(stages, packPoint)))
    forEachPointPair(rel, packPoint);
  if (conflictingSlot >= 0) {
    return builder.emitError()
           << "layout maps two distinct data values to the same slot "
           << conflictingSlot << "; a non-replicated value cannot be "
           << "packed into this (non-injective) layout";
  }

  // Keep the rows that hold a nonzero value, in increasing order.
  SmallVector<std::pair<int64_t, unsigned>> kept;
  for (auto [row, buffer] : bufferOfRow) {
    if (llvm::any_of(buffers[buffer], [](char c) { return c != 0; }))
      kept.push_back({row, buffer});
  }
  llvm::sort(kept);

  if (kept.empty()) {
    auto zeroOp = arith::ConstantOp::create(builder, targetType,
                                            builder.getZeroAttr(targetType));
    createdOpCallback(zeroOp);
    return zeroOp.getResult();
  }

  int64_t numKept = kept.size();
  auto rowsType =
      RankedTensorType::get({numKept, rowLength}, targetType.getElementType());
  size_t numBytes = static_cast<size_t>(numKept) * rowBytes;
  std::optional<AsmResourceBlob> blob;
  std::vector<char> rawBuffer;
  char* rowsData;
  if (resourceAttr) {
    blob = HeapAsmResourceBlob::allocate(
        numBytes, resourceAttr.getRawHandle().getBlob()->getDataAlignment(),
        /*dataIsMutable=*/true);
    rowsData = blob->getMutableData().data();
  } else {
    rawBuffer.resize(numBytes);
    rowsData = rawBuffer.data();
  }
  SmallVector<int64_t> indices;
  for (auto [i, entry] : llvm::enumerate(kept)) {
    indices.push_back(entry.first);
    std::memcpy(rowsData + i * rowBytes, buffers[entry.second].data(),
                rowBytes);
  }
  // The full row buffers are no longer needed.
  buffers.clear();
  written.clear();

  TypedAttr rowsAttr;
  if (resourceAttr) {
    std::string resourceName = resourceAttr.getRawHandle().getKey().str();
    resourceName += "_packed";
    rowsAttr = DenseResourceElementsAttr::get(rowsType, resourceName,
                                              std::move(*blob));
  } else {
    rowsAttr = DenseElementsAttr::getFromRawBuffer(rowsType, rawBuffer);
  }
  auto rowsOp = arith::ConstantOp::create(builder, rowsAttr);
  createdOpCallback(rowsOp);
  auto indicesType = RankedTensorType::get({numKept, 1}, builder.getI64Type());
  auto indicesOp = arith::ConstantOp::create(
      builder, DenseElementsAttr::get(indicesType, ArrayRef<int64_t>(indices)));
  createdOpCallback(indicesOp);
  auto zerosOp = arith::ConstantOp::create(builder, targetType,
                                           builder.getZeroAttr(targetType));
  createdOpCallback(zerosOp);
  auto scatterOp = tensor::ScatterOp::create(
      builder, targetType, rowsOp.getResult(), zerosOp.getResult(),
      indicesOp.getResult(), builder.getDenseI64ArrayAttr({0}),
      builder.getUnitAttr());
  createdOpCallback(scatterOp);
  return scatterOp.getResult();
}

std::optional<SparsePackedRows> getSparsePackedRows(Value packed) {
  auto scatterOp = packed.getDefiningOp<tensor::ScatterOp>();
  if (!scatterOp || scatterOp.getScatterDims() != ArrayRef<int64_t>{0} ||
      !isZeroScalarOrSplat(scatterOp.getDest()))
    return std::nullopt;
  auto rows = dyn_cast<TypedValue<RankedTensorType>>(scatterOp.getSource());
  if (!rows || rows.getType().getRank() != 2 ||
      !rows.getDefiningOp<arith::ConstantOp>())
    return std::nullopt;
  DenseIntElementsAttr indicesAttr;
  if (!matchPattern(scatterOp.getIndices(), m_Constant(&indicesAttr)))
    return std::nullopt;
  SparsePackedRows result{rows, {}};
  for (const APInt& index : indicesAttr.getValues<APInt>())
    result.indices.push_back(index.getSExtValue());
  return result;
}

static FailureOr<Value> implementAssignLayoutStep(
    Value input, LayoutAttr layout, Type targetTypeTy,
    ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback,
    ArrayRef<int64_t> domainSchedule = {},
    CodegenStrategy strategy = CodegenStrategy::AUTO,
    ArrayRef<presburger::IntegerRelation> stages = {},
    bool sparseRows = false) {
  presburger::IntegerRelation rel = layout.getIntegerRelation();
  RankedTensorType targetType = cast<RankedTensorType>(targetTypeTy);
  auto elementType = getElementTypeOrSelf(input.getType());
  unsigned numRangeVars = rel.getNumRangeVars();

  auto dataSemanticType = dyn_cast<RankedTensorType>(input.getType());
  if (dataSemanticType) {
    for (unsigned i = 0; i < dataSemanticType.getRank(); ++i) {
      rel.addBound(presburger::BoundType::LB,
                   rel.getVarKindOffset(presburger::VarKind::Domain) + i, 0);
      rel.addBound(presburger::BoundType::UB,
                   rel.getVarKindOffset(presburger::VarKind::Domain) + i,
                   dataSemanticType.getDimSize(i) - 1);
    }
  }

  LLVM_DEBUG(llvm::dbgs() << "implementAssignLayoutStep on input: "
                          << input.getType() << " with layout: " << layout
                          << " targetType: " << targetType << "\n");

  // If the input is a constant zero, then the output will be a constant zero
  // since we zero-fill slots.
  if (isZeroScalarOrSplat(input)) {
    auto zeroOp = arith::ConstantOp::create(builder, targetType,
                                            builder.getZeroAttr(targetType));
    createdOpCallback(zeroOp);
    return zeroOp.getResult();
  }

  // The input came from an empty tensor, so we can just create an empty
  // ciphertext semantic tensor type.
  if (auto emptyOp = dyn_cast_or_null<tensor::EmptyOp>(input.getDefiningOp())) {
    auto emptyCiphertextOp = tensor::EmptyOp::create(
        builder, builder.getLoc(), targetType.getShape(),
        targetType.getElementType());
    createdOpCallback(emptyCiphertextOp);
    return emptyCiphertextOp.getResult();
  }

  // The result can be simplified if the layout is dense in the ciphertext type,
  // and the input is a scalar, a constant splat, or a single-element tensor
  // (whose dense packing is a broadcast of its lone element).
  SplatElementsAttr splatAttr;
  bool inputIsScalar = !dataSemanticType;
  bool inputIsSplatConstant = matchPattern(input, m_Constant(&splatAttr));
  bool inputIsSingleElementTensor = dataSemanticType &&
                                    dataSemanticType.hasStaticShape() &&
                                    dataSemanticType.getNumElements() == 1;
  if ((inputIsScalar || inputIsSplatConstant || inputIsSingleElementTensor) &&
      isDenseLayout(rel, targetType)) {
    // Regardless of being constant or not, a scalar can be splat into the
    // ciphertext tensor.
    if (inputIsScalar) {
      auto splatOp = tensor::SplatOp::create(builder, targetType, input);
      createdOpCallback(splatOp);
      return splatOp.getResult();
    }
    if (inputIsSplatConstant) {
      auto constantOp = arith::ConstantOp::create(
          builder, targetType,
          SplatElementsAttr::get(targetType,
                                 splatAttr.getSplatValue<TypedAttr>()));
      createdOpCallback(constantOp);
      return constantOp.getResult();
    }
    // A non-constant single-element tensor: the loop-generator path below
    // handles it correctly, but emits one iteration per slot whose body is
    // loop-invariant; extract the element once and splat it instead.
    auto zero = arith::ConstantIndexOp::create(builder, 0);
    createdOpCallback(zero);
    SmallVector<Value> zeroIndices(dataSemanticType.getRank(),
                                   zero.getResult());
    auto extractOp = tensor::ExtractOp::create(builder, input, zeroIndices);
    createdOpCallback(extractOp);
    auto splatOp =
        tensor::SplatOp::create(builder, targetType, extractOp.getResult());
    createdOpCallback(splatOp);
    return splatOp.getResult();
  }

  DenseElementsAttr constantAttr;
  DenseResourceElementsAttr resourceAttr;
  ArrayRef<char> resourceRaw;
  bool isDenseConstant = matchPattern(input, m_Constant(&constantAttr));
  if (!isDenseConstant) {
    if (auto cstOp =
            dyn_cast_or_null<arith::ConstantOp>(input.getDefiningOp())) {
      if ((resourceAttr =
               dyn_cast<DenseResourceElementsAttr>(cstOp.getValue()))) {
        resourceRaw = resourceAttr.getData();
      }
    }
  }
  bool isResourceConstant = isFoldableResourceConstant(input);
  auto tryFolding = [&]() -> FailureOr<Value> {
    if (!dataSemanticType) return failure();
    LLVM_DEBUG(llvm::dbgs() << "Detected constant input, evaluating layout\n");
    int64_t numTargetElements = targetType.getNumElements();

    // Row-major strides let us flatten a multi-dimensional point with plain
    // integer math, avoiding per-element getFlattenedIndex() interface lookups
    auto rowMajorStrides = [](ArrayRef<int64_t> shape) {
      SmallVector<int64_t> strides(shape.size(), 1);
      for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * shape[i + 1];
      return strides;
    };
    SmallVector<int64_t> srcStrides =
        rowMajorStrides(dataSemanticType.getShape());
    SmallVector<int64_t> dstStrides = rowMajorStrides(targetType.getShape());
    auto flatten = [](ArrayRef<int64_t> point, ArrayRef<int64_t> strides) {
      int64_t flat = 0;
      for (size_t i = 0; i < point.size(); ++i) flat += point[i] * strides[i];
      return flat;
    };
    bool srcIsSplat = isDenseConstant && constantAttr.isSplat();

    // Fast path: for byte-aligned int/float element types, pack directly into a
    // raw byte buffer rather than building an N-element SmallVector<Attribute>
    // and re-encoding it via DenseElementsAttr::get().
    if (elementType.isIntOrFloat() &&
        elementType.getIntOrFloatBitWidth() % 8 == 0) {
      unsigned byteWidth = elementType.getIntOrFloatBitWidth() / 8;
      ArrayRef<char> srcRaw =
          isDenseConstant ? constantAttr.getRawData() : resourceRaw;
      if (sparseRows && targetType.getRank() == 2) {
        return foldSparseRows(builder, createdOpCallback, targetType, rel,
                              stages, srcRaw, srcStrides, byteWidth, srcIsSplat,
                              resourceAttr);
      }
      // Pack directly into the buffer the constant takes over: a heap blob for
      // a resource constant, a byte vector for a dense one.
      size_t numBytes = static_cast<size_t>(numTargetElements) * byteWidth;
      std::optional<AsmResourceBlob> packedBlob;
      std::vector<char> rawBuffer;
      MutableArrayRef<char> packed;
      if (isResourceConstant) {
        packedBlob = HeapAsmResourceBlob::allocate(
            numBytes, resourceAttr.getRawHandle().getBlob()->getDataAlignment(),
            /*dataIsMutable=*/true);
        packed = packedBlob->getMutableData();
        std::memset(packed.data(), 0, numBytes);
      } else {
        rawBuffer.assign(numBytes, 0);
        packed = MutableArrayRef<char>(rawBuffer.data(), rawBuffer.size());
      }

      std::vector<bool> written(srcIsSplat ? 0 : numTargetElements, false);
      int64_t conflictingSlot = -1;
      auto packPoint = [&](ArrayRef<int64_t> domainPoint,
                           ArrayRef<int64_t> rangePoint) {
        int64_t dstFlat = flatten(rangePoint, dstStrides);
        if (dstFlat < 0 || dstFlat >= numTargetElements) return;
        int64_t srcFlat = srcIsSplat ? 0 : flatten(domainPoint, srcStrides);
        char* dst = packed.data() + static_cast<size_t>(dstFlat) * byteWidth;
        const char* src =
            srcRaw.data() + static_cast<size_t>(srcFlat) * byteWidth;
        if (!srcIsSplat && written[dstFlat] &&
            std::memcmp(dst, src, byteWidth) != 0) {
          if (conflictingSlot < 0) conflictingSlot = dstFlat;
          return;
        }
        if (!srcIsSplat) written[dstFlat] = true;
        std::memcpy(dst, src, byteWidth);
      };
      // `stages` are the layouts `layout` was composed from. Following the
      // points through them one at a time avoids the locals the composition
      // introduces for the intermediate coordinates.
      if (failed(forEachComposedRelationPoint(stages, packPoint)))
        forEachPointPair(rel, packPoint);
      if (conflictingSlot >= 0) {
        return builder.emitError()
               << "layout maps two distinct data values to the same slot "
               << conflictingSlot << "; a non-replicated value cannot be "
               << "packed into this (non-injective) layout";
      }

      TypedAttr packedConstantAttr;
      if (isResourceConstant) {
        std::string resourceName = resourceAttr.getRawHandle().getKey().str();
        resourceName += "_packed";
        packedConstantAttr = DenseResourceElementsAttr::get(
            targetType, resourceName, std::move(*packedBlob));
      } else {
        packedConstantAttr = DenseElementsAttr::getFromRawBuffer(
            targetType, ArrayRef<char>(rawBuffer.data(), rawBuffer.size()));
      }
      auto constantOp = arith::ConstantOp::create(builder, builder.getLoc(),
                                                  packedConstantAttr);
      createdOpCallback(constantOp);
      return constantOp.getResult();
    }

    // Fallback for sub-byte element types (e.g. i1): build the packed constant
    // from boxed Attributes.
    Attribute zeroAttr = builder.getZeroAttr(elementType);
    SmallVector<Attribute> packedValues(numTargetElements, zeroAttr);
    Attribute splatValue =
        srcIsSplat ? constantAttr.getSplatValue<Attribute>() : Attribute();
    auto srcValues = constantAttr.getValues<Attribute>();
    std::vector<bool> written(srcIsSplat ? 0 : numTargetElements, false);
    int64_t conflictingSlot = -1;
    forEachPointPair(
        rel, [&](ArrayRef<int64_t> domainPoint, ArrayRef<int64_t> rangePoint) {
          int64_t dstFlat = flatten(rangePoint, dstStrides);
          if (dstFlat < 0 || dstFlat >= numTargetElements) return;
          Attribute val = srcIsSplat ? splatValue
                                     : srcValues[static_cast<size_t>(
                                           flatten(domainPoint, srcStrides))];
          if (!srcIsSplat && written[dstFlat] && packedValues[dstFlat] != val) {
            if (conflictingSlot < 0) conflictingSlot = dstFlat;
            return;
          }
          if (!srcIsSplat) written[dstFlat] = true;
          packedValues[dstFlat] = val;
        });
    if (conflictingSlot >= 0) {
      return builder.emitError()
             << "layout maps two distinct data values to the same slot "
             << conflictingSlot << "; a non-replicated value cannot be packed "
             << "into this (non-injective) layout";
    }

    auto packedConstantAttr =
        DenseElementsAttr::get(targetType, ArrayRef<Attribute>(packedValues));
    auto constantOp = arith::ConstantOp::create(builder, builder.getLoc(),
                                                packedConstantAttr);
    createdOpCallback(constantOp);
    return constantOp.getResult();
  };

  bool shouldFold = false;
  if ((isDenseConstant || isResourceConstant) && dataSemanticType) {
    if (foldsRegardlessOfSize(input, strategy)) {
      shouldFold = true;
    } else if (strategy == CodegenStrategy::AUTO) {
      if (rel.getNumLocalVars() > 5) {
        LLVM_DEBUG(
            llvm::dbgs()
            << "Relation has many existentials, folding constant to avoid "
               "loop generation hangs\n");
        shouldFold = true;
      } else {
        int64_t relSize = relationSize(rel);
        if (relSize >= 0 && relSize <= 16384) {
          shouldFold = true;
        } else {
          LLVM_DEBUG(
              llvm::dbgs()
              << "Relation size " << relSize
              << " exceeds threshold 16384, skipping constant folding\n");
        }
      }
    }
  }

  if (shouldFold) {
    auto folded = tryFolding();
    if (succeeded(folded)) {
      return folded.value();
    }
    return failure();
  }

  // If the input has a (multi-dimensional) cyclic CRT layout, we directly
  // compute logical coordinates via modular remainder operations (arith.remsi)
  // to avoid ISL codegen overhead.
  // We require at least 2 dimensions to avoid interrupting `elementwise_layout`
  // test.
  int64_t numSlots = targetType.getShape().back();
  if (dataSemanticType && dataSemanticType.getRank() >= 2 &&
      isRelationCyclic(dataSemanticType, numSlots, rel)) {
    return implementCyclicAssignLayoutStep(input, dataSemanticType, targetType,
                                           builder, createdOpCallback);
  }

  auto zeroOp = arith::ConstantOp::create(builder, targetType,
                                          builder.getZeroAttr(targetType));
  createdOpCallback(zeroOp);
  Value targetTensor = zeroOp.getResult();

  MLIRLoopNestGenerator generator(builder, createdOpCallback);

  SmallVector<int> domainIndices = llvm::to_vector(llvm::map_range(
      domainSchedule, [](int64_t idx) { return static_cast<int>(idx); }));

  int numDomainVars = rel.getNumDomainVars();
  llvm::BitVector present(numDomainVars);
  for (int var : domainIndices) {
    if (var >= 0 && var < numDomainVars) {
      present.set(var);
    }
  }
  for (int i = 0; i < numDomainVars; ++i) {
    if (!present.test(i)) {
      domainIndices.push_back(i);
    }
  }
  auto loopNestCstr = generateLoopNestAsCStr(rel, domainIndices);
  if (failed(loopNestCstr)) {
    return builder.emitError() << "Failed to generate loop nest for relation "
                               << printRelation(rel);
  }
  LLVM_DEBUG(llvm::dbgs() << "Generating loop nest assignment for relation "
                          << loopNestCstr.value() << "\n");

  auto loop = generator.generateForLoop(
      rel, {targetTensor},
      [&](OpBuilder& builder, Location loc, ValueRange exprs,
          ValueRange iterArgs) {
        Value extracted = input;
        auto dataSemanticType = dyn_cast<RankedTensorType>(input.getType());
        if (dataSemanticType) {
          SmallVector<Value> extractIndices;
          for (Value idx : exprs.take_front(dataSemanticType.getRank())) {
            extractIndices.push_back(arith::IndexCastOp::create(
                builder, loc, builder.getIndexType(), idx));
          }
          extracted =
              tensor::ExtractOp::create(builder, loc, input, extractIndices);
        }

        SmallVector<Value> insertIndices;
        unsigned relationDomainSize = rel.getNumDomainVars();
        for (Value idx : exprs.slice(relationDomainSize, numRangeVars)) {
          insertIndices.push_back(arith::IndexCastOp::create(
              builder, loc, builder.getIndexType(), idx));
        }
        auto inserted = tensor::InsertOp::create(builder, loc, extracted,
                                                 iterArgs[0], insertIndices);
        return scf::ValueVector({inserted});
      },
      domainIndices);

  if (failed(loop)) {
    return builder.emitError() << "Failed to generate loop nest";
  }

  createdOpCallback(loop.value());
  return loop.value().getResults()[0];
}

FailureOr<Value> implementAssignLayout(
    Value input, Attribute layout, int64_t minSlotCount,
    ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback,
    ArrayRef<int64_t> domainSchedule, CodegenStrategy strategy,
    bool sparseRows) {
  OpBuilder::InsertionGuard guard(builder);

  if (auto arrayAttr = dyn_cast<ArrayAttr>(layout)) {
    // Folding step by step would enumerate every point of each intermediate
    // layout, e.g. a conv filter's whole expanded Toeplitz matrix. Folding
    // through the composed layout only visits the points the input maps to.
    if (arrayAttr.size() > 1 && foldsRegardlessOfSize(input, strategy)) {
      auto lastLayout = cast<LayoutAttr>(arrayAttr[arrayAttr.size() - 1]);
      Type targetType = materializeLayout(getElementTypeOrSelf(input.getType()),
                                          lastLayout, minSlotCount);
      std::vector<presburger::IntegerRelation> stages;
      for (Attribute attr : arrayAttr)
        stages.push_back(cast<LayoutAttr>(attr).getIntegerRelation());
      return implementAssignLayoutStep(
          input, LayoutAttr::composeLayouts(arrayAttr, builder.getContext()),
          targetType, builder, createdOpCallback, /*domainSchedule=*/{},
          strategy, stages, sparseRows);
    }

    Value currentInput = input;
    for (size_t i = 0; i < arrayAttr.size(); ++i) {
      auto layoutAttr = cast<LayoutAttr>(arrayAttr[i]);
      bool isLast = (i == arrayAttr.size() - 1);
      Type targetType;
      auto elementType = getElementTypeOrSelf(currentInput.getType());
      if (isLast) {
        targetType = materializeLayout(elementType, layoutAttr, minSlotCount);
      } else {
        auto intermediateType =
            getIntermediateTargetType(elementType, layoutAttr, builder);
        if (failed(intermediateType)) return failure();
        targetType = intermediateType.value();
      }
      auto result = implementAssignLayoutStep(
          currentInput, layoutAttr, targetType, builder, createdOpCallback,
          /*domainSchedule=*/{}, strategy, /*stages=*/{},
          /*sparseRows=*/sparseRows && isLast);
      if (failed(result)) {
        return failure();
      }
      currentInput = result.value();
    }
    return currentInput;
  }

  if (LayoutAttr layoutAttr = dyn_cast<LayoutAttr>(layout)) {
    auto elementType = getElementTypeOrSelf(input.getType());
    Type targetType = materializeLayout(elementType, layoutAttr, minSlotCount);
    return implementAssignLayoutStep(input, layoutAttr, targetType, builder,
                                     createdOpCallback, domainSchedule,
                                     strategy, /*stages=*/{}, sparseRows);
  } else if (DenseIntElementsAttr elementAttr =
                 dyn_cast<DenseIntElementsAttr>(layout)) {
    Type targetType = materializePermutationLayout(input.getType(), elementAttr,
                                                   minSlotCount);
    return implementAssignLayoutPermutation(input, elementAttr, targetType,
                                            builder, createdOpCallback);
  }
  return builder.emitError() << "Unsupported layout attribute type: " << layout;
}

FailureOr<Value> implementUnpackOp(
    tensor_ext::UnpackOp op, ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback) {
  OpBuilder::InsertionGuard guard(builder);
  if (auto layoutAttr = dyn_cast<LayoutAttr>(op.getLayout())) {
    return implementUnpackOpStep(op.getValue(), layoutAttr,
                                 op.getResult().getType(), builder,
                                 createdOpCallback);
  }

  if (auto arrayAttr = dyn_cast<ArrayAttr>(op.getLayout())) {
    // Unpack through the composed layout, not step by step. ISL codegen on an
    // intermediate layout can be very slow, e.g. on the pixel shuffle of a
    // strided conv result. The composed layout maps the data indices to slots
    // directly.
    return implementUnpackOpStep(
        op.getValue(),
        LayoutAttr::composeLayouts(arrayAttr, builder.getContext()),
        op.getResult().getType(), builder, createdOpCallback);
  }

  return builder.emitError()
         << "Unsupported layout attribute type: " << op.getLayout();
}

}  // namespace heir
}  // namespace mlir
