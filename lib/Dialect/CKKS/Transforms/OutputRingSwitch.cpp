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
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtAttributes.h"
#include "lib/Dialect/TensorExt/IR/TensorExtDialect.h"
#include "lib/Parameters/RLWESecurityParams.h"
#include "lib/Utils/Layout/IslConversion.h"
#include "llvm/include/llvm/ADT/STLExtras.h"       // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"     // from @llvm-project
#include "llvm/include/llvm/Support/Debug.h"       // from @llvm-project
#include "llvm/include/llvm/Support/MathExtras.h"  // from @llvm-project
#include "mlir/include/mlir/Analysis/Presburger/IntegerRelation.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/IndexingUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/AttrTypeSubElements.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"             // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"           // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"         // from @llvm-project
#include "mlir/include/mlir/IR/OperationSupport.h"     // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"          // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"            // from @llvm-project

#define DEBUG_TYPE "output-ring-switch"

namespace mlir {
namespace heir {
namespace ckks {

#define GEN_PASS_DEF_OUTPUTRINGSWITCH
#include "lib/Dialect/CKKS/Transforms/Passes.h.inc"

namespace {

// The smallest ring the RLWE security table covers.
constexpr int64_t kMinRingDegree = 1024;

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

// The function the server runs for `entry`: the one holding its
// server.evaluate role (after split preprocessing, `entry` only calls it), or
// `entry` itself when no function holds the role.
func::FuncOp findEvaluateFunction(ModuleOp module, func::FuncOp entry) {
  func::FuncOp evaluate = entry;
  module.walk([&](func::FuncOp func) {
    if (!hasInterfaceRole(func, kServerEvaluateRole))
      return WalkResult::advance();
    auto name = getInterfaceAttr(func, kServerEvaluateRole)
                    .getAs<StringAttr>("func_name");
    if (!name || name.getValue() != entry.getSymName())
      return WalkResult::advance();
    evaluate = func;
    return WalkResult::interrupt();
  });
  return evaluate;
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

// log2(q_0 * P): the modulus of the level-0 key switch into the smaller ring.
double logLevelZeroKeySwitchModulus(lwe::LWECiphertextType type,
                                    SchemeParamAttr schemeParam) {
  double bits = std::log2(
      type.getModulusChain().getElements()[0].getValue().roundToDouble());
  for (int64_t prime : schemeParam.getP().asArrayRef())
    bits += std::log2(static_cast<double>(prime));
  return bits;
}

// Reduces one ciphertext to level 0 and moves it to the ring of degree
// `degree`.
Value switchCiphertext(OpBuilder& builder, Location loc, Value ciphertext,
                       int64_t degree) {
  auto type = cast<lwe::LWECiphertextType>(ciphertext.getType());
  if (int64_t level = type.getModulusChain().getCurrent(); level > 0)
    ciphertext = LevelReduceOp::create(builder, loc, ciphertext,
                                       builder.getI64IntegerAttr(level))
                     .getResult();
  auto switched = lwe::cloneWithRingDegree(
      cast<lwe::LWECiphertextType>(ciphertext.getType()), degree);
  return RingSwitchOp::create(builder, loc, switched, ciphertext).getResult();
}

// switchCiphertext on each element of a ciphertext or a static tensor of
// them. The pass runs after the ops were scalarized, so it scalarizes the ones
// it adds.
Value switchValue(OpBuilder& builder, Location loc, Value value,
                  int64_t degree) {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType) return switchCiphertext(builder, loc, value, degree);
  SmallVector<Value> elements;
  SmallVector<int64_t> strides = computeSuffixProduct(tensorType.getShape());
  for (int64_t flat = 0; flat < tensorType.getNumElements(); ++flat) {
    SmallVector<Value> indices;
    for (int64_t index : delinearize(flat, strides))
      indices.push_back(arith::ConstantIndexOp::create(builder, loc, index));
    Value element = tensor::ExtractOp::create(builder, loc, value, indices);
    elements.push_back(switchCiphertext(builder, loc, element, degree));
  }
  auto resultType = tensorType.clone(elements.front().getType());
  return tensor::FromElementsOp::create(builder, loc, resultType, elements);
}

// Sets result `index` of `func` to `type`, and so the results of the calls to
// it and of the functions that return those results.
void retypeResult(ModuleOp module, func::FuncOp func, unsigned index,
                  Type type) {
  SmallVector<Type> results(func.getResultTypes());
  results[index] = type;
  func.setFunctionType(
      FunctionType::get(func.getContext(), func.getArgumentTypes(), results));
  std::optional<SymbolTable::UseRange> uses = func.getSymbolUses(module);
  if (!uses) return;
  for (const SymbolTable::SymbolUse& use : *uses) {
    auto call = dyn_cast<func::CallOp>(use.getUser());
    if (!call) continue;
    Value result = call.getResult(index);
    result.setType(type);
    for (OpOperand& operand : result.getUses())
      if (isa<func::ReturnOp>(operand.getOwner()))
        retypeResult(module, call->getParentOfType<func::FuncOp>(),
                     operand.getOperandNumber(), type);
  }
}

// Records in kOutputRingsAttrName that result `index` of `entry` leaves in
// the ring of degree 2^logDegree, so the interface can serialize it.
void recordOutputRing(ModuleOp module, func::FuncOp entry, int64_t index,
                      int64_t logDegree) {
  MLIRContext* ctx = module.getContext();
  NamedAttrList entries;
  if (auto rings = module->getAttrOfType<DictionaryAttr>(kOutputRingsAttrName))
    entries.append(rings.getValue());
  SmallVector<int64_t> degrees(entry.getNumResults(), 0);
  if (auto existing =
          dyn_cast_or_null<DenseI64ArrayAttr>(entries.get(entry.getSymName())))
    llvm::copy(existing.asArrayRef(), degrees.begin());
  degrees[index] = logDegree;
  entries.set(entry.getSymNameAttr(), DenseI64ArrayAttr::get(ctx, degrees));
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
      switchResult(module, entry, index.getInt(), helper, schemeParam);
    }
  }

  // The result's layout comes from `entry`, which the client sees; the
  // switch goes into the function the server evaluates.
  void switchResult(ModuleOp module, func::FuncOp entry, int64_t index,
                    func::FuncOp helper, SchemeParamAttr schemeParam) {
    func::FuncOp evaluate = findEvaluateFunction(module, entry);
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
    auto originalType = entry.getResultAttrOfType<tensor_ext::OriginalTypeAttr>(
        index, tensor_ext::TensorExtDialect::kOriginalTypeAttrName);
    auto layout =
        originalType
            ? dyn_cast<tensor_ext::LayoutAttr>(originalType.getLayout())
            : nullptr;
    if (!layout) {
      LLVM_DEBUG(llvm::dbgs() << "result " << index << " of @"
                              << entry.getSymName() << " has no layout\n");
      return;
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
      return;
    }

    int64_t period = smallestPeriod(layout.getIntegerRelation(), *numSlots);
    // A ring of degree M holds M / 2 slots, and the switch averages slots
    // M / 2 apart, so the layout's period must fit them.
    int64_t byPeriod = 2 * period;
    int64_t byRatio = degree >> kMaxRingSwitchLogRatio;
    // The switch key lives at level 0 in the smaller ring and must be secure
    // there.
    int64_t bySecurity = computeRingDim(
        static_cast<int>(
            std::ceil(logLevelZeroKeySwitchModulus(ctType, schemeParam))),
        kMinRingDegree);
    int64_t target = std::max({byPeriod, byRatio, bySecurity, kMinRingDegree,
                               int64_t{1} << minLogDegree.getValue()});
    LLVM_DEBUG(llvm::dbgs()
               << "result " << index << " of @" << entry.getSymName()
               << ": period " << period << " in " << *numSlots
               << " slots, ring " << degree << " -> " << target << " (period "
               << byPeriod << ", ratio " << byRatio << ", security "
               << bySecurity << ")\n");
    if (target >= degree) return;

    auto returnOp =
        cast<func::ReturnOp>(evaluate.getBody().back().getTerminator());
    OpBuilder builder(returnOp);
    Value switched = switchValue(builder, returnOp.getLoc(),
                                 returnOp.getOperand(index), target);
    returnOp.setOperand(index, switched);
    retypeResult(module, evaluate, index, switched.getType());

    recordOutputRing(module, entry, index, llvm::Log2_64(target));
    retypeDecryptHelper(helper, lwe::getCtTy(switched), degree);
  }
};

}  // namespace

}  // namespace ckks
}  // namespace heir
}  // namespace mlir
