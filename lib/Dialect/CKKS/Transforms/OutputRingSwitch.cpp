#include "lib/Dialect/CKKS/Transforms/OutputRingSwitch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

#include "include/isl/ctx.h"  // from @isl
#include "include/isl/map.h"  // from @isl
#include "include/isl/set.h"  // from @isl
#include "lib/Dialect/CKKS/IR/CKKSAttributes.h"
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CKKS/IR/CKKSOps.h"
#include "lib/Dialect/LWE/IR/LWEOps.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/Mgmt/IR/MgmtAttributes.h"
#include "lib/Dialect/Mgmt/IR/MgmtDialect.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "lib/Parameters/RLWESecurityParams.h"
#include "lib/Utils/Layout/IslConversion.h"
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"            // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"       // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AttrTypeSubElements.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"          // from @llvm-project
#include "mlir/include/mlir/IR/OperationSupport.h"      // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project

#define DEBUG_TYPE "output-ring-switch"

namespace mlir {
namespace heir {
namespace ckks {

#define GEN_PASS_DEF_OUTPUTRINGSWITCH
#include "lib/Dialect/CKKS/Transforms/Passes.h.inc"

// The widest ratio one ring-switch key spans (see ckks.ring_switch).
constexpr int64_t kMaxRingSwitchLogRatio = 4;
// The smallest ring the RLWE security table covers.
constexpr int64_t kMinRingDegree = 1024;

bool isLayoutPeriodic(const presburger::IntegerRelation& relation,
                      int64_t period, int64_t numSlots) {
  // A layout maps data indices to [ct, slot].
  if (relation.getNumRangeVars() != 2) return false;
  if (period >= numSlots) return true;

  isl_ctx* ctx = isl_ctx_alloc();
  isl_basic_map* basic = convertRelationToBasicMap(relation, ctx);
  if (!basic) {
    isl_ctx_free(ctx);
    return false;
  }
  isl_map* layout = isl_map_from_basic_map(basic);
  std::string p = std::to_string(period);
  std::string n = std::to_string(numSlots);
  // Every placement at slot s < numSlots - period, moved to s + period ...
  std::string shiftText = "{ [ct, s] -> [ct, t] : t = s + " + p +
                          " and 0 <= s and s + " + p + " < " + n + " }";
  isl_map* shifted = isl_map_apply_range(
      isl_map_copy(layout), isl_map_read_from_str(ctx, shiftText.c_str()));
  // ... must be exactly the placements at slots period <= t < numSlots.
  std::string upperText = "{ [ct, t] : " + p + " <= t < " + n + " }";
  isl_map* upper = isl_map_intersect_range(
      layout, isl_set_read_from_str(ctx, upperText.c_str()));
  isl_bool equal = isl_map_is_equal(shifted, upper);
  isl_map_free(shifted);
  isl_map_free(upper);
  isl_ctx_free(ctx);
  return equal == isl_bool_true;
}

namespace {

// The smallest power-of-two period of the layout within numSlots slots.
int64_t smallestPeriod(const presburger::IntegerRelation& relation,
                       int64_t numSlots) {
  for (int64_t period = 1; period < numSlots; period *= 2)
    if (isLayoutPeriodic(relation, period, numSlots)) return period;
  return numSlots;
}

// The number of slots the client decodes for result `index` of `entry`: the
// size of the cleartext each rlwe_decode in its decrypt helper produces. That
// is also the slot count the backends encode with.
std::optional<int64_t> decodedSlotCount(func::FuncOp helper) {
  std::optional<int64_t> slots;
  bool consistent = true;
  helper.walk([&](lwe::RLWEDecodeOp decode) {
    auto type = dyn_cast<RankedTensorType>(decode.getResult().getType());
    if (!type || !type.hasStaticShape()) {
      consistent = false;
      return;
    }
    int64_t count = type.getShape().back();
    if (slots && *slots != count) consistent = false;
    slots = count;
  });
  if (!consistent) return std::nullopt;
  return slots;
}

func::FuncOp findDecryptHelper(ModuleOp module, StringRef entryName,
                               int64_t index) {
  func::FuncOp found;
  module.walk([&](func::FuncOp func) {
    if (!hasInterfaceRole(func, kClientDecRole)) return WalkResult::advance();
    DictionaryAttr interface = getInterfaceAttr(func, kClientDecRole);
    auto name = interface.getAs<StringAttr>("func_name");
    auto position = interface.getAs<IntegerAttr>("index");
    if (!name || name.getValue() != entryName || !position ||
        position.getInt() != index)
      return WalkResult::advance();
    found = func;
    return WalkResult::interrupt();
  });
  return found;
}

// Retypes the decrypt helper: its ciphertext becomes `switched`, and the
// plaintexts and secret keys derived from it move to the same ring.
void retypeDecryptHelper(func::FuncOp helper, lwe::LWECiphertextType switched,
                         int64_t fromDegree) {
  MLIRContext* ctx = helper.getContext();
  AttrTypeReplacer replacer;
  replacer.addReplacement(
      [&](lwe::LWECiphertextType type) -> std::optional<Type> {
        if (lwe::getRingDegree(type) != fromDegree) return std::nullopt;
        return switched;
      });
  replacer.addReplacement(
      [&](lwe::LWEPlaintextType type) -> std::optional<Type> {
        if (type.getPlaintextSpace()
                .getRing()
                .getPolynomialModulus()
                .getPolynomial()
                .getDegree() != fromDegree)
          return std::nullopt;
        return lwe::LWEPlaintextType::get(ctx, switched.getPlaintextSpace());
      });
  replacer.addReplacement(
      [&](lwe::LWESecretKeyType type) -> std::optional<Type> {
        if (type.getRing().getPolynomialModulus().getPolynomial().getDegree() !=
            fromDegree)
          return std::nullopt;
        // The key's ring is the ciphertext's: the smaller degree and only
        // the level-0 prime.
        return lwe::LWESecretKeyType::get(
            ctx, type.getKey(), switched.getCiphertextSpace().getRing());
      });
  replacer.recursivelyReplaceElementsIn(helper, /*replaceAttrs=*/true,
                                        /*replaceLocs=*/false,
                                        /*replaceTypes=*/true);
}

// log2(q_0 * ... * q_level * P): the modulus a key switch at `level` in the
// smaller ring works with.
double logKeySwitchModulus(lwe::LWECiphertextType type, int64_t level,
                           SchemeParamAttr schemeParam) {
  double bits = 0;
  auto elements = type.getModulusChain().getElements();
  for (int64_t i = 0; i <= level; ++i)
    bits += elements[i].getValue().logBase2() + 1;
  for (int64_t prime : schemeParam.getP().asArrayRef())
    bits += std::log2(static_cast<double>(prime));
  return bits;
}

struct OutputRingSwitch : impl::OutputRingSwitchBase<OutputRingSwitch> {
  using OutputRingSwitchBase::OutputRingSwitchBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto schemeParam = module->getAttrOfType<SchemeParamAttr>(
        CKKSDialect::kSchemeParamAttrName);
    if (!schemeParam) {
      module.emitError() << "output-ring-switch requires the "
                         << CKKSDialect::kSchemeParamAttrName
                         << " module attribute";
      return signalPassFailure();
    }

    SmallVector<func::FuncOp> helpers;
    module.walk([&](func::FuncOp func) {
      if (hasInterfaceRole(func, kClientDecRole)) helpers.push_back(func);
    });
    for (func::FuncOp helper : helpers) {
      DictionaryAttr interface = getInterfaceAttr(helper, kClientDecRole);
      auto name = interface.getAs<StringAttr>("func_name");
      auto index = interface.getAs<IntegerAttr>("index");
      if (!name || !index) continue;
      auto entry = module.lookupSymbol<func::FuncOp>(name);
      if (!entry || entry.isExternal()) continue;
      if (failed(
              switchResult(module, entry, index.getInt(), helper, schemeParam)))
        return signalPassFailure();
    }
  }

  // Records in kOutputRingsAttrName that result `index` of `entry` leaves in
  // the ring of degree 2^logDegree, so the interface can serialize it.
  static void recordOutputRing(ModuleOp module, func::FuncOp entry,
                               int64_t index, int64_t logDegree) {
    MLIRContext* ctx = module.getContext();
    NamedAttrList entries;
    if (auto rings =
            module->getAttrOfType<DictionaryAttr>(kOutputRingsAttrName))
      entries.append(rings.getValue());
    SmallVector<int64_t> degrees(entry.getNumResults(), 0);
    if (auto existing = dyn_cast_or_null<DenseI64ArrayAttr>(
            entries.get(entry.getSymName())))
      llvm::copy(existing.asArrayRef(), degrees.begin());
    degrees[index] = logDegree;
    entries.set(entry.getSymNameAttr(), DenseI64ArrayAttr::get(ctx, degrees));
    module->setAttr(kOutputRingsAttrName, entries.getDictionary(ctx));
  }

  LogicalResult switchResult(ModuleOp module, func::FuncOp entry, int64_t index,
                             func::FuncOp helper, SchemeParamAttr schemeParam) {
    if (index < 0 || index >= entry.getNumResults()) return success();
    auto ctType = dyn_cast<lwe::LWECiphertextType>(
        getElementTypeOrSelf(entry.getResultTypes()[index]));
    if (!ctType || !ctType.getModulusChain()) return success();
    auto originalType = entry.getResultAttrOfType<tensor_ext::OriginalTypeAttr>(
        index, tensor_ext::TensorExtDialect::kOriginalTypeAttrName);
    auto layout =
        originalType
            ? dyn_cast<tensor_ext::LayoutAttr>(originalType.getLayout())
            : nullptr;
    if (!layout) {
      LLVM_DEBUG(llvm::dbgs() << "result " << index << " of @"
                              << entry.getSymName() << " has no layout\n");
      return success();
    }
    std::optional<int64_t> numSlots = decodedSlotCount(helper);
    if (!numSlots || !llvm::isPowerOf2_64(*numSlots)) return success();

    int64_t degree = lwe::getRingDegree(ctType);
    int64_t period = smallestPeriod(layout.getIntegerRelation(), *numSlots);
    // A ring of degree M holds M / 2 slots, and the switch averages slots
    // M / 2 apart, so the layout's period must fit them.
    int64_t byPeriod = 2 * period;
    int64_t byRatio = degree >> kMaxRingSwitchLogRatio;
    // The switch key lives at level 0 in the smaller ring and must be secure
    // there.
    int64_t bySecurity = computeRingDim(
        static_cast<int>(
            std::ceil(logKeySwitchModulus(ctType, 0, schemeParam))),
        kMinRingDegree);
    int64_t target = std::max({byPeriod, byRatio, bySecurity, kMinRingDegree,
                               int64_t{1} << minLogDegree.getValue()});
    LLVM_DEBUG(llvm::dbgs()
               << "result " << index << " of @" << entry.getSymName()
               << ": period " << period << " in " << *numSlots
               << " slots, ring " << degree << " -> " << target << " (period "
               << byPeriod << ", ratio " << byRatio << ", security "
               << bySecurity << ")\n");
    if (target >= degree) return success();

    // Drop to level 0, then switch, right before the entry returns.
    auto returnOp =
        cast<func::ReturnOp>(entry.getBody().back().getTerminator());
    OpBuilder builder(returnOp);
    Value value = returnOp.getOperand(index);
    if (int64_t level = ctType.getModulusChain().getCurrent(); level > 0)
      value = LevelReduceOp::create(builder, returnOp.getLoc(), value,
                                    builder.getI64IntegerAttr(level))
                  .getResult();
    lwe::LWECiphertextType switched =
        lwe::cloneWithRingDegree(lwe::getCtTy(value), target);
    Type switchedType = switched;
    if (auto tensorType = dyn_cast<RankedTensorType>(value.getType()))
      switchedType = tensorType.clone(switched);
    value =
        RingSwitchOp::create(builder, returnOp.getLoc(), switchedType, value)
            .getResult();
    returnOp.setOperand(index, value);

    SmallVector<Type> results(entry.getResultTypes());
    results[index] = switchedType;
    entry.setFunctionType(FunctionType::get(entry.getContext(),
                                            entry.getArgumentTypes(), results));
    if (auto mgmt = entry.getResultAttrOfType<mgmt::MgmtAttr>(
            index, mgmt::MgmtDialect::kArgMgmtAttrName))
      entry.setResultAttr(
          index, mgmt::MgmtDialect::kArgMgmtAttrName,
          mgmt::MgmtAttr::get(entry.getContext(), /*level=*/0,
                              mgmt.getDimension(), mgmt.getScale()));

    recordOutputRing(module, entry, index, llvm::Log2_64(target));
    retypeDecryptHelper(helper, switched, degree);
    if (auto mgmt = helper.getArgAttrOfType<mgmt::MgmtAttr>(
            0, mgmt::MgmtDialect::kArgMgmtAttrName))
      helper.setArgAttr(
          0, mgmt::MgmtDialect::kArgMgmtAttrName,
          mgmt::MgmtAttr::get(entry.getContext(), /*level=*/0,
                              mgmt.getDimension(), mgmt.getScale()));
    return success();
  }
};

}  // namespace

}  // namespace ckks
}  // namespace heir
}  // namespace mlir
