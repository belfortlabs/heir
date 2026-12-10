#include "lib/Transforms/ImportUserAnnotations/ImportUserAnnotations.h"

#include <algorithm>
#include <optional>

#include "llvm/include/llvm/ADT/DenseMap.h"              // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Linalg/IR/Linalg.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Attributes.h"             // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                  // from @llvm-project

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

// The range an annotation gives, if it has both bounds.
std::optional<Range> rangeOf(DictionaryAttr annotation) {
  auto lower = annotation.getAs<FloatAttr>(kDomainLower);
  auto upper = annotation.getAs<FloatAttr>(kDomainUpper);
  if (!lower || !upper) return std::nullopt;
  return Range{lower.getValueAsDouble(), upper.getValueAsDouble()};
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
      for (NamedAttribute entry : annotation) {
        StringRef name = entry.getName().getValue();
        if (name == kDomainLower || name == kDomainUpper) continue;
        func.setArgAttr(i, entry.getName(), entry.getValue());
      }
      if (!func.isExternal()) {
        if (std::optional<Range> range = rangeOf(annotation))
          ranges.insert({func.getArgument(i), *range});
      }
      func.removeArgAttr(i, builder.getStringAttr(kUserAttr));
    }

    LogicalResult result = success();
    func.walk([&](Operation* op) {
      if (failed(result)) return;
      // The operation reads its operands before it defines its results.
      setDomain(op, ranges, builder);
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
        if (std::optional<Range> range =
                rangeOf(cast<DictionaryAttr>(annotations[i])))
          ranges.insert({op->getResult(i), *range});
      }
      op->removeAttr(kUserAttr);
    });
    return result;
  }

  // Sets the domain of a linalg operation to the range of its annotated
  // operands.
  void setDomain(Operation* op, const llvm::DenseMap<Value, Range>& ranges,
                 Builder& builder) {
    if (!isa<linalg::LinalgOp>(op)) return;
    if (op->hasAttr(kDomainLower) || op->hasAttr(kDomainUpper)) return;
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
