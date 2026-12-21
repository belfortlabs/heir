#include "lib/Dialect/CKKS/Transforms/OutputLevelReduce.h"

#include <cstdint>
#include <optional>
#include <string>

#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CKKS/Transforms/OutputResults.h"
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/Cheddar/IR/CheddarDialect.h"
#include "lib/Dialect/LWE/IR/LWEAttributes.h"
#include "lib/Dialect/LWE/IR/LWEOps.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/Polynomial/IR/PolynomialAttributes.h"
#include "lib/Utils/EntryInterfaceUtils.h"
#include "llvm/include/llvm/Support/Debug.h"             // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AttrTypeSubElements.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"            // from @llvm-project
#include "mlir/include/mlir/IR/TypeUtilities.h"          // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project

#define DEBUG_TYPE "output-level-reduce"

namespace mlir {
namespace heir {
namespace ckks {

#define GEN_PASS_DEF_OUTPUTLEVELREDUCE
#include "lib/Dialect/CKKS/Transforms/Passes.h.inc"

namespace {

// Retypes the decrypt helper for a result reduced from `from` to `level`: its
// ciphertexts of that ring and level move to `level`, and the secret keys
// that decrypt them follow the ciphertext ring, which loses the dropped
// limbs. The plaintexts, ring and scale stay.
void retypeDecryptHelper(func::FuncOp helper, lwe::LWECiphertextType from,
                         int64_t level) {
  MLIRContext* ctx = helper.getContext();
  int64_t fromLevel = from.getModulusChain().getCurrent();
  polynomial::RingAttr fromRing = from.getCiphertextSpace().getRing();
  polynomial::RingAttr toRing =
      lwe::cloneAtLevel(from, level).getCiphertextSpace().getRing();
  AttrTypeReplacer replacer;
  replacer.addReplacement(
      [&](lwe::LWECiphertextType type) -> std::optional<Type> {
        if (!type.getModulusChain() ||
            type.getModulusChain().getCurrent() != fromLevel ||
            type.getCiphertextSpace().getRing() != fromRing)
          return std::nullopt;
        return lwe::cloneAtLevel(type, level);
      });
  replacer.addReplacement(
      [&](lwe::LWESecretKeyType type) -> std::optional<Type> {
        if (type.getRing() != fromRing) return std::nullopt;
        return lwe::LWESecretKeyType::get(ctx, type.getKey(), toRing);
      });
  replacer.recursivelyReplaceElementsIn(helper, /*replaceAttrs=*/true,
                                        /*replaceLocs=*/false,
                                        /*replaceTypes=*/true);
}

struct OutputLevelReduce : impl::OutputLevelReduceBase<OutputLevelReduce> {
  using OutputLevelReduceBase::OutputLevelReduceBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    cheddar::ParameterSetAttr parameterSet = parameterSetOf(module);
    if (!parameterSet) {
      module.emitWarning() << "output-level-reduce found neither "
                           << cheddar::kParameterSetAttrName << " nor "
                           << CKKSDialect::kSchemeParamAttrName
                           << ", so the results keep their levels";
      return;
    }
    for (StringRef entryName : entriesWithDecryptHelpers(module)) {
      FailureOr<EntryFunctions> functions = findEntry(module, entryName);
      if (failed(functions)) continue;
      // The recorded ranges are on the entry's contract.
      if (!functions->contract || functions->contract.isExternal()) continue;
      for (auto [index, helper] : functions->outputHelpers)
        reduceResult(module, *functions, index, helper, parameterSet);
    }
  }

  // The functions of the entry `entryName`. The pass only shrinks results, so
  // an entry whose interface is incomplete keeps its results as they are: its
  // errors become a warning, and the passes that need the entry report them.
  FailureOr<EntryFunctions> findEntry(ModuleOp module, StringRef entryName) {
    std::string reason;
    FailureOr<EntryFunctions> functions = failure();
    {
      ScopedDiagnosticHandler capture(&getContext(), [&](Diagnostic& diag) {
        if (diag.getSeverity() != DiagnosticSeverity::Error) return failure();
        if (reason.empty()) reason = diag.str();
        return success();
      });
      functions = findEntryFunctions(module, entryName);
    }
    if (failed(functions))
      module.emitWarning() << "output-level-reduce skips entry '" << entryName
                           << "': " << reason;
    return functions;
  }

  // The range comes from `entry`, which the client sees; the reduction goes
  // into the function the server evaluates.
  void reduceResult(ModuleOp module, const EntryFunctions& functions,
                    int64_t index, func::FuncOp helper,
                    cheddar::ParameterSetAttr parameterSet) {
    func::FuncOp entry = functions.contract;
    // After split preprocessing, `entry` only calls the function holding the
    // server.evaluate role.
    func::FuncOp evaluate = functions.evaluate ? functions.evaluate : entry;
    if (index < 0 || index >= entry.getNumResults() ||
        index >= evaluate.getNumResults() || evaluate.isExternal())
      return;
    Type resultType = evaluate.getResultTypes()[index];
    auto ctType =
        dyn_cast<lwe::LWECiphertextType>(getElementTypeOrSelf(resultType));
    if (!ctType || !ctType.getModulusChain()) return;
    if (auto tensorType = dyn_cast<RankedTensorType>(resultType);
        tensorType && !tensorType.hasStaticShape())
      return;

    int64_t level = ctType.getModulusChain().getCurrent();
    int64_t target = lowestFittingLevel(entry, index, ctType, parameterSet);
    LLVM_DEBUG(llvm::dbgs()
               << "result " << index << " of @" << entry.getSymName()
               << ": level " << level << " -> " << target << "\n");
    if (target >= level) return;
    if (!onlyReturned(module, evaluate, index, entry)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "result " << index << " of @" << evaluate.getSymName()
                 << " is not returned only through @" << entry.getSymName()
                 << "\n");
      return;
    }

    // Every exit returns the reduced value, so the result type stays the
    // same across them.
    Value reduced;
    for (Block& block : evaluate.getBody()) {
      auto returnOp = dyn_cast<func::ReturnOp>(block.getTerminator());
      if (!returnOp) continue;
      OpBuilder builder(returnOp);
      reduced =
          mapCiphertexts(builder, returnOp.getLoc(), returnOp.getOperand(index),
                         [&](OpBuilder& b, Location loc, Value ciphertext) {
                           return reduceToLevel(b, loc, ciphertext, target);
                         });
      returnOp.setOperand(index, reduced);
    }
    retypeResult(module, evaluate, index, reduced.getType());
    retypeDecryptHelper(helper, ctType, target);
  }
};

}  // namespace

}  // namespace ckks
}  // namespace heir
}  // namespace mlir
