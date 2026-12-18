#include "lib/Dialect/CKKS/Transforms/OutputRingSwitch.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

#include "cyclops_planner.h"  // from @heir//bazel/cyclops:planner
#include "include/isl/ctx.h"  // from @isl
#include "include/isl/map.h"  // from @isl
#include "include/isl/set.h"  // from @isl
#include "lib/Dialect/CKKS/IR/CKKSAttributes.h"
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CKKS/IR/CKKSOps.h"
#include "lib/Dialect/CKKS/Transforms/OutputResults.h"
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/Cheddar/IR/CheddarDialect.h"
#include "lib/Dialect/LWE/IR/LWEAttributes.h"
#include "lib/Dialect/LWE/IR/LWEOps.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "lib/Target/Cheddar/CyclopsParams.h"
#include "lib/Target/Cheddar/CyclopsPlanner.h"
#include "lib/Utils/EntryInterfaceUtils.h"
#include "lib/Utils/Layout/IslConversion.h"
#include "llvm/include/llvm/ADT/STLExtras.h"       // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"     // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"       // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"  // from @llvm-project
#include "mlir/include/mlir/Analysis/Presburger/IntegerRelation.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AttrTypeSubElements.h"    // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"               // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"      // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"           // from @llvm-project
#include "mlir/include/mlir/IR/OperationSupport.h"       // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"              // from @llvm-project

#define DEBUG_TYPE "output-ring-switch"

namespace mlir {
namespace heir {
namespace ckks {

#define GEN_PASS_DEF_OUTPUTRINGSWITCH
#include "lib/Dialect/CKKS/Transforms/Passes.h.inc"

namespace {

// Whether a layout relation `data -> [ct, slot]` assigns slot s and slot
// s + period of the same ciphertext the same data, for every s with
// s + period < numSlots. Slots the relation leaves empty must be empty at both
// ends.
bool isLayoutPeriodic(const presburger::IntegerRelation& relation,
                      int64_t period, int64_t numSlots) {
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

// The smallest power-of-two period of the layout within numSlots slots.
int64_t smallestPeriod(const presburger::IntegerRelation& relation,
                       int64_t numSlots) {
  for (int64_t period = 1; period < numSlots; period *= 2)
    if (isLayoutPeriodic(relation, period, numSlots)) return period;
  return numSlots;
}

// The number of slots `helper` decodes: the size of the cleartext each of its
// rlwe_decodes produces.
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

// Reduces one ciphertext to level 0 and moves it to the ring of degree
// `degree`.
Value switchCiphertext(OpBuilder& builder, Location loc, Value ciphertext,
                       int64_t degree) {
  ciphertext = reduceToLevel(builder, loc, ciphertext, /*level=*/0);
  auto switched = lwe::cloneWithRingDegree(
      cast<lwe::LWECiphertextType>(ciphertext.getType()), degree);
  return RingSwitchOp::create(builder, loc, switched, ciphertext).getResult();
}

// Records in kOutputRingsAttrName that result `index` of `entry` leaves in
// the ring of degree 2^logDegree, so the interface can serialize it. The
// record is keyed by the entry's logical name, as the emitter reads it.
void recordOutputRing(ModuleOp module, const EntryFunctions& functions,
                      int64_t index, int64_t logDegree) {
  func::FuncOp entry = functions.contract;
  MLIRContext* ctx = module.getContext();
  NamedAttrList entries;
  if (auto rings = module->getAttrOfType<DictionaryAttr>(kOutputRingsAttrName))
    entries.append(rings.getValue());
  SmallVector<int64_t> degrees(entry.getNumResults(), 0);
  if (auto existing =
          dyn_cast_or_null<DenseI64ArrayAttr>(entries.get(functions.entryName)))
    llvm::copy(existing.asArrayRef(), degrees.begin());
  degrees[index] = logDegree;
  entries.set(StringAttr::get(ctx, functions.entryName),
              DenseI64ArrayAttr::get(ctx, degrees));
  module->setAttr(kOutputRingsAttrName, entries.getDictionary(ctx));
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
    cheddar::ParameterSetAttr parameterSet = parameterSetOf(module);

    // Created on the first result the planner is asked about.
    cheddar::CyclopsParams params(nullptr, nullptr);
    for (StringRef entryName : entriesWithDecryptHelpers(module)) {
      FailureOr<EntryFunctions> functions =
          findEntryFunctions(module, entryName);
      if (failed(functions)) return signalPassFailure();
      // The layouts come from the entry's contract.
      if (!functions->contract || functions->contract.isExternal()) continue;
      for (auto [index, helper] : functions->outputHelpers)
        if (failed(switchResult(module, *functions, index, helper, parameterSet,
                                params)))
          return signalPassFailure();
    }
  }

  // The smallest log2 degree from `minLog` up whose level-0 ring-switch key
  // Cyclops accepts, as the planner computes it from the module's parameters.
  // With cheddar.ring_profiles, only the file's rings, with their secrets,
  // are candidates.
  FailureOr<int64_t> secureLogDegree(ModuleOp module,
                                     cheddar::ParameterSetAttr parameterSet,
                                     cheddar::CyclopsParams& params,
                                     int64_t minLog) {
    const cheddar::CyclopsPlanner& api = cheddar::getCyclopsPlanner();
    if (!api.ringSwitchError.empty()) {
      module.emitError() << "output-ring-switch needs a Cyclops planner with "
                            "cyclops_min_ring_switch_log_degree: "
                         << api.ringSwitchError;
      return failure();
    }
    auto report = [&](StringRef message) {
      module.emitError() << "Cyclops planner failed: " << message;
    };
    if (!params) {
      params = cheddar::createCyclopsParams(api, parameterSet, report);
      if (!params) return failure();
    }
    SmallVector<cyclops_ring_profile> profiles;
    auto recorded =
        module->getAttrOfType<ArrayAttr>(cheddar::kRingProfilesAttrName);
    if (recorded)
      for (auto ring : recorded.getAsRange<cheddar::RingProfileAttr>())
        profiles.push_back({static_cast<int>(ring.getLogN()),
                            static_cast<int>(ring.getHammingWeight()),
                            ring.getMaxLogPq().getValueAsDouble()});
    int logDegree = 0;
    char* error = nullptr;
    if (api.cyclops_min_ring_switch_log_degree(
            params.get(), /*level=*/0, minLog,
            recorded ? profiles.data() : nullptr, profiles.size(), &logDegree,
            &error) != 0) {
      report(error ? error : "out of memory");
      api.cyclops_free_error(error);
      return failure();
    }
    return logDegree;
  }

  // The result's layout comes from `entry`, which the client sees; the
  // switch goes into the function the server evaluates.
  LogicalResult switchResult(ModuleOp module, const EntryFunctions& functions,
                             int64_t index, func::FuncOp helper,
                             cheddar::ParameterSetAttr parameterSet,
                             cheddar::CyclopsParams& params) {
    func::FuncOp entry = functions.contract;
    // After split preprocessing, `entry` only calls the function holding the
    // server.evaluate role.
    func::FuncOp evaluate = functions.evaluate ? functions.evaluate : entry;
    if (index < 0 || index >= entry.getNumResults() ||
        index >= evaluate.getNumResults() || evaluate.isExternal())
      return success();
    Type resultType = evaluate.getResultTypes()[index];
    auto ctType =
        dyn_cast<lwe::LWECiphertextType>(getElementTypeOrSelf(resultType));
    if (!ctType || !ctType.getModulusChain()) return success();
    if (auto tensorType = dyn_cast<RankedTensorType>(resultType);
        tensorType && !tensorType.hasStaticShape())
      return success();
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

    int64_t degree = lwe::getRingDegree(ctType);
    // The switch averages slots across the whole ring, but the layout only
    // describes the slots the client decodes. Those are all the slots only
    // when the module encodes exactly that many, so that the encoding repeats
    // them.
    std::optional<int64_t> numSlots = decodedSlotCount(helper);
    if (!numSlots || !llvm::isPowerOf2_64(*numSlots) ||
        *numSlots != getEncodedSlotCount(module, degree / 2)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "result " << index << " of @" << entry.getSymName()
                 << " is not decoded from all encoded slots\n");
      return success();
    }

    int64_t period = smallestPeriod(layout.getIntegerRelation(), *numSlots);
    // A ring of degree M holds M / 2 slots, and the switch averages slots
    // M / 2 apart, so the layout's period must fit them.
    int64_t byPeriod = 2 * period;
    int64_t byRatio = degree >> kMaxRingSwitchLogRatio;
    int64_t lowest = std::max({byPeriod, byRatio,
                               int64_t{1} << cheddar::kMinCyclopsLogDegree,
                               int64_t{1} << minLogDegree.getValue()});
    if (lowest >= degree) return success();
    // The switch key is encrypted under the smaller ring's secret, so Cyclops
    // must accept the level-0 key-switch modulus there.
    FailureOr<int64_t> logTarget = secureLogDegree(module, parameterSet, params,
                                                   llvm::Log2_64_Ceil(lowest));
    if (failed(logTarget)) return failure();
    int64_t target = int64_t{1} << *logTarget;
    LLVM_DEBUG(llvm::dbgs()
               << "result " << index << " of @" << entry.getSymName()
               << ": period " << period << " in " << *numSlots
               << " slots, ring " << degree << " -> " << target << " (period "
               << byPeriod << ", ratio " << byRatio << ")\n");
    if (target >= degree) return success();
    if (lowestFittingLevel(entry, index, ctType, parameterSet) != 0) {
      LLVM_DEBUG(llvm::dbgs()
                 << "result " << index << " of @" << entry.getSymName()
                 << " may not fit in the level-0 modulus\n");
      return success();
    }
    if (!onlyReturned(module, evaluate, index, entry)) {
      LLVM_DEBUG(llvm::dbgs()
                 << "result " << index << " of @" << evaluate.getSymName()
                 << " is not returned only through @" << entry.getSymName()
                 << "\n");
      return success();
    }

    // Every exit returns the switched value, so the result type stays the
    // same across them.
    Value switched;
    for (Block& block : evaluate.getBody()) {
      auto returnOp = dyn_cast<func::ReturnOp>(block.getTerminator());
      if (!returnOp) continue;
      OpBuilder builder(returnOp);
      switched =
          mapCiphertexts(builder, returnOp.getLoc(), returnOp.getOperand(index),
                         [&](OpBuilder& b, Location loc, Value ciphertext) {
                           return switchCiphertext(b, loc, ciphertext, target);
                         });
      returnOp.setOperand(index, switched);
    }
    retypeResult(module, evaluate, index, switched.getType());

    recordOutputRing(module, functions, index, llvm::Log2_64(target));
    retypeDecryptHelper(helper, lwe::getCtTy(switched), degree);
    return success();
  }
};

}  // namespace

}  // namespace ckks
}  // namespace heir
}  // namespace mlir
