#include "lib/Dialect/Preprocessing/Conversions/PreprocessingToCheddar/PreprocessingToCheddar.h"

#include <cstdint>
#include <optional>
#include <utility>

#include "lib/Analysis/PreprocessingStorageLayoutAnalysis/PreprocessingStorageLayoutAnalysis.h"
#include "lib/Dialect/Cheddar/IR/CheddarDialect.h"
#include "lib/Dialect/Cheddar/IR/CheddarTypes.h"
#include "lib/Dialect/Preprocessing/Conversions/Util.h"
#include "lib/Dialect/Preprocessing/IR/PreprocessingDialect.h"
#include "lib/Dialect/Preprocessing/IR/PreprocessingOps.h"
#include "lib/Dialect/Preprocessing/IR/PreprocessingTypes.h"
#include "lib/Utils/ConversionUtils.h"
#include "lib/Utils/Utils.h"
#include "llvm/include/llvm/ADT/STLExtras.h"    // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Affine/IR/AffineDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/ArithDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/Bufferization.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Bufferization/IR/BufferizationDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRef.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/MemRef/IR/MemRefDialect.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/TensorDialect.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"  // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"         // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"         // from @llvm-project
#include "mlir/include/mlir/IR/ValueRange.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Visitors.h"      // from @llvm-project
#include "mlir/include/mlir/Interfaces/DestinationStyleOpInterface.h"  // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project
#include "mlir/include/mlir/Support/WalkResult.h"     // from @llvm-project
#include "mlir/include/mlir/Transforms/DialectConversion.h"  // from @llvm-project

// IWYU pragma: begin_keep
#include "mlir/include/mlir/Dialect/Affine/IR/AffineOps.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
// IWYU pragma: end_keep

namespace mlir::heir::preprocessing {

#define GEN_PASS_DEF_PREPROCESSINGTOCHEDDAR
#include "lib/Dialect/Preprocessing/Conversions/PreprocessingToCheddar/PreprocessingToCheddar.h.inc"

namespace {

// Cheddar represents a single plaintext as a rank-0
// `tensor<!cheddar.plaintext>`. A memref element type cannot be a tensor, so
// the storage memref holds the unwrapped scalar element.
//
// Move-only payloads (`!cheddar.plaintext`, etc.) are lowered via subviews
// with destination-passing semantics: stores use materialize_in_destination,
// and loads update Cheddar DPS users in place to borrow from the storage
// subview. Non-move-only rank-0 tensors bridge via tensor.extract and
// tensor.from_elements.
Type unwrapRank0Tensor(Type type) {
  if (auto tensorType = dyn_cast<RankedTensorType>(type);
      tensorType && tensorType.getRank() == 0)
    return tensorType.getElementType();
  return type;
}

bool isMoveOnlyPayload(Type type) {
  return isa<cheddar::CiphertextType, cheddar::PlaintextType,
             cheddar::ConstantType, cheddar::EvalKeyType>(
      unwrapRank0Tensor(type));
}

// One preprocessing storage value maps to one flat memref per element type.
class CheddarPreprocessingTypeConverter : public TypeConverter {
 public:
  explicit CheddarPreprocessingTypeConverter(
      const PreprocessingStorageLayoutAnalysis& analysis) {
    addConversion([](Type type) { return type; });
    addConversion([&analysis](PreprocessingStorageType type,
                              SmallVectorImpl<Type>& results) {
      for (Type elementType : uniqueElementTypes(type)) {
        int64_t totalSize = analysis.getTotalSize(elementType).value_or(0);
        Type unwrapped = unwrapRank0Tensor(elementType);
        if (!BaseMemRefType::isValidElementType(unwrapped)) return failure();
        results.push_back(MemRefType::get({totalSize}, unwrapped));
      }
      return success();
    });
  }
};

Value makeRankZeroSubview(ConversionPatternRewriter& rewriter, Location loc,
                          Value storage, Value index) {
  SmallVector<OpFoldResult> offsets{index};
  SmallVector<OpFoldResult> sizes{rewriter.getIndexAttr(1)};
  SmallVector<OpFoldResult> strides{rewriter.getIndexAttr(1)};
  SmallVector<int64_t> resultShape;
  auto resultType = memref::SubViewOp::inferRankReducedResultType(
      resultShape, cast<MemRefType>(storage.getType()), offsets, sizes,
      strides);
  return memref::SubViewOp::create(rewriter, loc, resultType, storage, offsets,
                                   sizes, strides)
      .getResult();
}

struct StoreOpPattern : public OpConversionPattern<StoreOp> {
  using OneToNOpAdaptor =
      typename OpConversionPattern<StoreOp>::OneToNOpAdaptor;

  StoreOpPattern(const TypeConverter& converter, MLIRContext* context,
                 const PreprocessingStorageLayoutAnalysis& analysis)
      : OpConversionPattern(converter, context), analysis(analysis) {}

  LogicalResult matchAndRewrite(
      StoreOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto storageType =
        cast<PreprocessingStorageType>(op.getStorage().getType());
    FailureOr<SiteIndex> site =
        resolveSite(op, storageType, op.getElementType(), op.getSiteId(),
                    adaptor.getIndices(), analysis, rewriter);
    if (failed(site)) return failure();
    ValueRange storageValues = adaptor.getStorage();
    if (site->elementIndex >= static_cast<int>(storageValues.size()))
      return op->emitOpError() << "storage index out of bounds";

    if (adaptor.getValue().size() != 1)
      return op->emitOpError()
             << "expected exactly one SSA value for stored value";

    Value value = adaptor.getValue().front();
    if (isMoveOnlyPayload(op.getElementType())) {
      Value slot = makeRankZeroSubview(rewriter, op.getLoc(),
                                       storageValues[site->elementIndex],
                                       site->linearIndex);
      // This is a destination constraint, not a payload copy. The standard
      // empty-tensor-elimination pass redirects the producer's tensor.empty
      // destination to this slot before One-Shot Bufferize. If it cannot do
      // so, bufferization leaves a memcpy that the EmitC lowering rejects for
      // move-only payloads.
      bufferization::MaterializeInDestinationOp::create(
          rewriter, op.getLoc(), TypeRange{}, value, slot,
          rewriter.getUnitAttr(), rewriter.getUnitAttr());
      rewriter.eraseOp(op);
      return success();
    }
    if (auto tensorType = dyn_cast<RankedTensorType>(value.getType())) {
      if (tensorType.getRank() != 0) {
        return op->emitOpError()
               << "expected rank-0 tensor or scalar stored value, got: "
               << tensorType;
      }
      value =
          tensor::ExtractOp::create(rewriter, op.getLoc(), value, ValueRange{});
    }
    memref::StoreOp::create(rewriter, op.getLoc(), value,
                            storageValues[site->elementIndex],
                            site->linearIndex);
    rewriter.eraseOp(op);
    return success();
  }

 private:
  const PreprocessingStorageLayoutAnalysis& analysis;
};

struct LoadOpPattern : public OpConversionPattern<LoadOp> {
  using OneToNOpAdaptor = typename OpConversionPattern<LoadOp>::OneToNOpAdaptor;

  LoadOpPattern(const TypeConverter& converter, MLIRContext* context,
                const PreprocessingStorageLayoutAnalysis& analysis)
      : OpConversionPattern(converter, context), analysis(analysis) {}

  LogicalResult matchAndRewrite(
      LoadOp op, OneToNOpAdaptor adaptor,
      ConversionPatternRewriter& rewriter) const override {
    auto storageType =
        cast<PreprocessingStorageType>(op.getStorage().getType());
    FailureOr<SiteIndex> site =
        resolveSite(op, storageType, op.getElementType(), op.getSiteId(),
                    adaptor.getIndices(), analysis, rewriter);
    if (failed(site)) return failure();
    ValueRange storageValues = adaptor.getStorage();
    if (site->elementIndex >= static_cast<int>(storageValues.size()))
      return op->emitOpError() << "storage index out of bounds";

    if (isMoveOnlyPayload(op.getElementType())) {
      if (std::optional<GatheredLoads> gathered = matchGatheredLoads(op)) {
        borrowGatheredLoads(*gathered, storageValues[site->elementIndex],
                            rewriter);
        return success();
      }
      Value slot = makeRankZeroSubview(rewriter, op.getLoc(),
                                       storageValues[site->elementIndex],
                                       site->linearIndex);
      // The storage owns the move-only payload. Cheddar consumers can borrow
      // it directly through their tensor-or-memref input operands; rebuilding
      // a tensor value here would ask One-Shot Bufferize to copy the payload.
      for (OpOperand& use :
           llvm::make_early_inc_range(op.getResult().getUses())) {
        if (!isBorrowingUse(use)) {
          return op->emitOpError()
                 << "move-only preprocessing loads must be borrowed by a "
                    "Cheddar DPS input operand";
        }
        rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(slot); });
      }
      rewriter.eraseOp(op);
      return success();
    }

    Value loaded = memref::LoadOp::create(rewriter, op.getLoc(),
                                          storageValues[site->elementIndex],
                                          site->linearIndex);
    if (auto tensorType =
            dyn_cast<RankedTensorType>(op.getResult().getType())) {
      if (tensorType.getRank() != 0) {
        return op->emitOpError()
               << "expected rank-0 tensor or scalar element type, got: "
               << tensorType;
      }
      auto result = tensor::FromElementsOp::create(
          rewriter, op.getLoc(), tensorType, ValueRange{loaded});
      rewriter.replaceOp(op, result);
    } else {
      rewriter.replaceOp(op, loaded);
    }
    return success();
  }

 private:
  // A use that can read a move-only payload in place, without copying it.
  static bool isBorrowingUse(OpOperand& use) {
    Operation* user = use.getOwner();
    auto dpsUser = dyn_cast<DestinationStyleOpInterface>(user);
    return dpsUser &&
           user->getName().getDialectNamespace() ==
               cheddar::CheddarDialect::getDialectNamespace() &&
           !dpsUser.isDpsInit(&use);
  }

  // A rank-1 tensor whose elements are all preprocessing loads, gathered by a
  // chain of tensor.insert_slice ops, and that is only read one element at a
  // time. Element k occupies storage slot `offset + k`.
  struct GatheredLoads {
    int64_t offset;
    // The gathering ops, last one first, and the loads they gather.
    SmallVector<tensor::InsertSliceOp> insertions;
    SmallVector<LoadOp> loads;
    SmallVector<tensor::ExtractSliceOp> extractions;
    // The tensor the chain starts from, if nothing else uses it.
    tensor::EmptyOp empty;
  };

  // Matches the tensor that gathers `op` with other loads when the gathered
  // elements are adjacent in storage, in element order. Such a tensor is a
  // view of the storage, so its readers can borrow from the storage directly.
  // Gathering the payloads into a tensor of their own would copy them.
  std::optional<GatheredLoads> matchGatheredLoads(LoadOp op) const {
    if (!op.getIndices().empty() || !op.getResult().hasOneUse())
      return std::nullopt;
    auto insertion =
        dyn_cast<tensor::InsertSliceOp>(*op.getResult().user_begin());
    if (!insertion || insertion.getSource() != op.getResult())
      return std::nullopt;
    // Find the last insertion of the chain, then walk it back to its start.
    while (insertion.getResult().hasOneUse()) {
      auto next =
          dyn_cast<tensor::InsertSliceOp>(*insertion.getResult().user_begin());
      if (!next || next.getDest() != insertion.getResult()) break;
      insertion = next;
    }
    RankedTensorType gatheredType = insertion.getResultType();
    if (gatheredType.getRank() != 1 || !gatheredType.hasStaticShape())
      return std::nullopt;
    int64_t numElements = gatheredType.getDimSize(0);

    GatheredLoads gathered;
    SmallVector<std::optional<int64_t>> offsets(numElements);
    Value dest;
    for (tensor::InsertSliceOp current = insertion; current;
         current = dest.getDefiningOp<tensor::InsertSliceOp>()) {
      if (current != insertion && !current.getResult().hasOneUse())
        return std::nullopt;
      auto load = current.getSource().getDefiningOp<LoadOp>();
      if (!load || !load.getIndices().empty() ||
          !load.getResult().hasOneUse() ||
          load.getStorage() != op.getStorage() ||
          load.getElementType() != op.getElementType())
        return std::nullopt;
      ArrayRef<int64_t> position = current.getStaticOffsets();
      if (position.size() != 1 || ShapedType::isDynamic(position[0]) ||
          current.getStaticSizes()[0] != 1 ||
          current.getStaticStrides()[0] != 1 || position[0] >= numElements ||
          offsets[position[0]])
        return std::nullopt;
      FailureOr<SiteLayout> layout =
          analysis.getLayout(load.getElementType(), load.getSiteId());
      if (failed(layout)) return std::nullopt;
      offsets[position[0]] = layout->offset;
      gathered.insertions.push_back(current);
      gathered.loads.push_back(load);
      dest = current.getDest();
    }
    auto empty = dest.getDefiningOp<tensor::EmptyOp>();
    if (!empty) return std::nullopt;
    if (dest.hasOneUse()) gathered.empty = empty;
    for (auto [element, offset] : llvm::enumerate(offsets))
      if (!offset || *offset != *offsets[0] + static_cast<int64_t>(element))
        return std::nullopt;
    gathered.offset = *offsets[0];

    for (OpOperand& use : insertion.getResult().getUses()) {
      auto extraction = dyn_cast<tensor::ExtractSliceOp>(use.getOwner());
      if (!extraction || extraction.getStaticSizes()[0] != 1 ||
          extraction.getStaticStrides()[0] != 1 ||
          extraction.getResultType() != op.getResult().getType() ||
          !llvm::all_of(extraction.getResult().getUses(), isBorrowingUse))
        return std::nullopt;
      gathered.extractions.push_back(extraction);
    }
    return gathered;
  }

  // Points every reader of the gathered tensor at the storage slot of the
  // element it reads, and removes the gathering.
  void borrowGatheredLoads(const GatheredLoads& gathered, Value storage,
                           ConversionPatternRewriter& rewriter) const {
    for (tensor::ExtractSliceOp extraction : gathered.extractions) {
      Location loc = extraction.getLoc();
      rewriter.setInsertionPoint(extraction);
      int64_t element = extraction.getStaticOffsets()[0];
      Value index = arith::ConstantIndexOp::create(
          rewriter, loc,
          gathered.offset + (ShapedType::isDynamic(element) ? 0 : element));
      if (ShapedType::isDynamic(element))
        index = arith::AddIOp::create(rewriter, loc, index,
                                      extraction.getOffsets()[0]);
      Value slot = makeRankZeroSubview(rewriter, loc, storage, index);
      for (OpOperand& use :
           llvm::make_early_inc_range(extraction.getResult().getUses()))
        rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(slot); });
      rewriter.eraseOp(extraction);
    }
    for (tensor::InsertSliceOp insertion : gathered.insertions)
      rewriter.eraseOp(insertion);
    for (LoadOp load : gathered.loads) rewriter.eraseOp(load);
    if (gathered.empty) rewriter.eraseOp(gathered.empty);
  }

  const PreprocessingStorageLayoutAnalysis& analysis;
};

struct PreprocessingToCheddar
    : impl::PreprocessingToCheddarBase<PreprocessingToCheddar> {
  void runOnOperation() override {
    ModuleOp module = getOperation();

    if (!containsDialects<PreprocessingDialect>(module)) {
      return;
    }

    PreprocessingStorageLayoutAnalysis analysis(module);
    if (!analysis.isValid()) {
      signalPassFailure();
      return;
    }

    if (analysis.getTotalSizes().empty()) {
      return;
    }

    CheddarPreprocessingTypeConverter typeConverter(analysis);
    ConversionTarget target(getContext());
    target.addIllegalDialect<PreprocessingDialect>();
    target.addLegalOp<LoadResourceOp>();
    target.addLegalDialect<bufferization::BufferizationDialect,
                           memref::MemRefDialect, tensor::TensorDialect,
                           arith::ArithDialect, affine::AffineDialect,
                           func::FuncDialect, cheddar::CheddarDialect>();

    RewritePatternSet patterns(&getContext());
    patterns.add<FlatEmptyOpPattern>(typeConverter, &getContext());
    patterns.add<StoreOpPattern, LoadOpPattern>(typeConverter, &getContext(),
                                                analysis);
    addStructuralConversionPatterns(typeConverter, patterns, target);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

}  // namespace

}  // namespace mlir::heir::preprocessing
