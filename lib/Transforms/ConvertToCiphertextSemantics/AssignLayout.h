#ifndef LIB_TRANSFORMS_CONVERTTOCIPHERTEXTSEMANTICS_ASSIGNLAYOUT_H_
#define LIB_TRANSFORMS_CONVERTTOCIPHERTEXTSEMANTICS_ASSIGNLAYOUT_H_

#include <cstdint>
#include <functional>
#include <optional>

#include "lib/Dialect/TensorExt/IR/TensorExtOps.h"
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"          // from @llvm-project
#include "mlir/include/mlir/IR/ImplicitLocOpBuilder.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"             // from @llvm-project
#include "mlir/include/mlir/IR/PatternMatch.h"          // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"    // from @llvm-project

namespace mlir {
namespace heir {

enum class CodegenStrategy {
  AUTO = 0,
  NEVER_FOLD = 1,
  FOLD_WHEN_POSSIBLE = 2,
};

// Lower tensor_ext.assign_layout. Returns the final value produced by the
// encoding implementation. Applies createdOpCallback to each created
// operation.
//
// With `sparseRows`, a constant input that folds into a 2-D packed constant
// folds into its nonzero rows only (see getSparsePackedRows), so that the
// rows a layout leaves empty are never allocated. Only a consumer that reads
// the rows with getSparsePackedRows may use the result.
FailureOr<Value> implementAssignLayout(
    Value input, Attribute layout, int64_t minSlotCount,
    ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback,
    ArrayRef<int64_t> domainSchedule = {},
    CodegenStrategy strategy = CodegenStrategy::AUTO, bool sparseRows = false);

// The nonzero rows of a packed constant that implementAssignLayout folded with
// `sparseRows`: row `indices[i]` of the packed value is row i of `rows`, and
// every other row is zero. The packed value is
//
//   tensor.scatter %rows into %zeros[%indices] scatter_dims([0]) unique
//
// with constant `rows`, a zero splat `zeros` and constant `indices`, in
// increasing order.
struct SparsePackedRows {
  TypedValue<RankedTensorType> rows;
  SmallVector<int64_t> indices;
};

// Returns the rows of `packed` when it has the form above.
std::optional<SparsePackedRows> getSparsePackedRows(Value packed);

// Lower tensor_ext.unpack. Returns the final value produced by the unpacking
// implementation. Applies createdOpCallback to each created operation.
FailureOr<Value> implementUnpackOp(
    tensor_ext::UnpackOp op, ImplicitLocOpBuilder& builder,
    const std::function<void(Operation*)>& createdOpCallback =
        [](Operation* op) {});

// A pattern to wrap implementUnpackOp
struct LowerUnpackOp : public OpRewritePattern<tensor_ext::UnpackOp> {
  using OpRewritePattern<tensor_ext::UnpackOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(tensor_ext::UnpackOp op,
                                PatternRewriter& rewriter) const override {
    ImplicitLocOpBuilder builder(op.getLoc(), rewriter);
    auto res = implementUnpackOp(op, builder);
    if (failed(res)) return failure();
    rewriter.replaceOp(op, res.value());
    return success();
  }
};

}  // namespace heir
}  // namespace mlir

#endif  // LIB_TRANSFORMS_CONVERTTOCIPHERTEXTSEMANTICS_ASSIGNLAYOUT_H_
