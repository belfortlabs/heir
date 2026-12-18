#include "lib/Dialect/CKKS/Transforms/OutputResults.h"

#include <cmath>
#include <cstdint>
#include <optional>

#include "lib/Dialect/CKKS/IR/CKKSAttributes.h"
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "lib/Dialect/CKKS/IR/CKKSOps.h"
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/LWE/IR/LWEAttributes.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Utils/EntryInterfaceUtils.h"
#include "llvm/include/llvm/ADT/STLExtras.h"             // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"           // from @llvm-project
#include "mlir/include/mlir/Dialect/Arith/IR/Arith.h"    // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"   // from @llvm-project
#include "mlir/include/mlir/Dialect/Tensor/IR/Tensor.h"  // from @llvm-project
#include "mlir/include/mlir/Dialect/Utils/IndexingUtils.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"           // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"         // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"       // from @llvm-project
#include "mlir/include/mlir/IR/SymbolTable.h"        // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"          // from @llvm-project

namespace mlir {
namespace heir {
namespace ckks {

SmallVector<StringRef> entriesWithDecryptHelpers(ModuleOp module) {
  SmallVector<StringRef> entryNames;
  module.walk([&](func::FuncOp func) {
    if (!hasInterfaceRole(func, kClientDecRole)) return;
    std::optional<StringRef> name = getRoleEntry(func, kClientDecRole);
    if (name && !llvm::is_contained(entryNames, *name))
      entryNames.push_back(*name);
  });
  return entryNames;
}

cheddar::ParameterSetAttr parameterSetOf(ModuleOp module) {
  if (auto imported = module->getAttrOfType<cheddar::ParameterSetAttr>(
          cheddar::kParameterSetAttrName))
    return imported;
  auto schemeParam =
      module->getAttrOfType<SchemeParamAttr>(CKKSDialect::kSchemeParamAttrName);
  if (!schemeParam) return {};
  return cheddar::ParameterSetAttr::get(
      module.getContext(), schemeParam.getLogN(),
      schemeParam.getLogDefaultScale(), schemeParam.getQ(), schemeParam.getP(),
      /*terminalPrimes=*/DenseI64ArrayAttr(),
      /*levelConfig=*/DenseI64ArrayAttr(), /*wordBits=*/std::nullopt,
      /*defaultEncryptionLevel=*/std::nullopt,
      /*additionalBase=*/DenseI64ArrayAttr(), /*defaultNumAux=*/std::nullopt,
      /*levelSpecificKs=*/BoolAttr(), /*maxKeySwitchAux=*/std::nullopt,
      /*maxLogPq=*/FloatAttr(), /*denseHammingWeight=*/std::nullopt,
      /*sparseHammingWeight=*/std::nullopt);
}

namespace {

// log2 of the modulus of each level of `parameterSet`, level 0 first: the
// product of the main and terminal primes its levelConfig pair names, as the
// Cyclops Parameter builds it (LevelToNP).
SmallVector<double> log2LevelModuli(cheddar::ParameterSetAttr parameterSet) {
  ArrayRef<int64_t> mainPrimes = parameterSet.getMainPrimes().asArrayRef();
  ArrayRef<int64_t> terminalPrimes;
  if (DenseI64ArrayAttr terminal = parameterSet.getTerminalPrimes())
    terminalPrimes = terminal.asArrayRef();
  auto log2Prefix = [](ArrayRef<int64_t> primes, int64_t count) {
    double result = 0;
    for (int64_t prime : primes.take_front(count))
      result += std::log2(static_cast<double>(prime));
    return result;
  };
  SmallVector<double> moduli;
  for (auto [numMain, numTerminal] : parameterSet.getLevelPairs())
    moduli.push_back(log2Prefix(mainPrimes, numMain) +
                     log2Prefix(terminalPrimes, numTerminal));
  return moduli;
}

// log2 of the canonical scale of each level, as the Cyclops Parameter
// computes it: 2^logScale at level 0, and at level i the geometric mean of
// the scale at level i - 1 and the modulus growth from level i - 1 to i.
SmallVector<double> log2CanonicalScales(cheddar::ParameterSetAttr parameterSet,
                                        ArrayRef<double> log2Moduli) {
  SmallVector<double> scales;
  for (auto [level, log2Modulus] : llvm::enumerate(log2Moduli)) {
    if (level == 0) {
      scales.push_back(static_cast<double>(parameterSet.getLogScale()));
      continue;
    }
    scales.push_back((scales.back() + log2Modulus - log2Moduli[level - 1]) / 2);
  }
  return scales;
}

}  // namespace

int64_t lowestFittingLevel(func::FuncOp entry, int64_t index,
                           lwe::LWECiphertextType ctType,
                           cheddar::ParameterSetAttr parameterSet) {
  int64_t level = ctType.getModulusChain().getCurrent();
  if (level == 0) return 0;
  auto logRange = entry.getResultAttrOfType<FloatAttr>(
      index, CKKSDialect::kLogRangeAttrName);
  if (!logRange || !parameterSet) return level;
  SmallVector<double> log2Moduli = log2LevelModuli(parameterSet);
  // The type's level must be a level of the runtime's chain.
  if (level >= static_cast<int64_t>(log2Moduli.size())) return level;
  SmallVector<double> log2Scales =
      log2CanonicalScales(parameterSet, log2Moduli);
  // The result's scale over the canonical scale of its level, which
  // LevelDownAndAdjustScale carries to the target level. HEIR's scale model
  // puts every level at 2^logScale.
  double logScaleOffset = lwe::getScalingFactorFromEncodingAttr(
                              ctType.getPlaintextSpace().getEncoding()) -
                          static_cast<double>(parameterSet.getLogScale());
  double logRangeBits = std::ceil(logRange.getValueAsDouble());
  for (int64_t candidate = 0; candidate < level; ++candidate) {
    double needed = logRangeBits + logScaleOffset + log2Scales[candidate] +
                    kLevelZeroMarginBits;
    if (needed <= log2Moduli[candidate]) return candidate;
  }
  return level;
}

Value reduceToLevel(OpBuilder& builder, Location loc, Value ciphertext,
                    int64_t level) {
  auto type = cast<lwe::LWECiphertextType>(ciphertext.getType());
  int64_t current = type.getModulusChain().getCurrent();
  if (current <= level) return ciphertext;
  return LevelReduceOp::create(builder, loc, ciphertext,
                               builder.getI64IntegerAttr(current - level))
      .getResult();
}

Value mapCiphertexts(
    OpBuilder& builder, Location loc, Value value,
    function_ref<Value(OpBuilder&, Location, Value)> transform) {
  auto tensorType = dyn_cast<RankedTensorType>(value.getType());
  if (!tensorType) return transform(builder, loc, value);
  if (tensorType.getNumElements() == 0) return value;
  SmallVector<Value> elements;
  SmallVector<int64_t> strides = computeSuffixProduct(tensorType.getShape());
  for (int64_t flat = 0; flat < tensorType.getNumElements(); ++flat) {
    SmallVector<Value> indices;
    for (int64_t index : delinearize(flat, strides))
      indices.push_back(arith::ConstantIndexOp::create(builder, loc, index));
    Value element = tensor::ExtractOp::create(builder, loc, value, indices);
    elements.push_back(transform(builder, loc, element));
  }
  auto resultType = tensorType.clone(elements.front().getType());
  return tensor::FromElementsOp::create(builder, loc, resultType, elements);
}

bool onlyReturned(ModuleOp module, func::FuncOp func, unsigned index,
                  func::FuncOp contract) {
  std::optional<SymbolTable::UseRange> uses = func.getSymbolUses(module);
  bool called = false;
  if (uses) {
    for (const SymbolTable::SymbolUse& use : *uses) {
      auto call = dyn_cast<func::CallOp>(use.getUser());
      if (!call) continue;
      if (func == contract) return false;
      called = true;
      for (OpOperand& operand : call.getResult(index).getUses()) {
        if (!isa<func::ReturnOp>(operand.getOwner())) return false;
        if (!onlyReturned(module, call->getParentOfType<func::FuncOp>(),
                          operand.getOperandNumber(), contract))
          return false;
      }
    }
  }
  return func == contract || called;
}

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

}  // namespace ckks
}  // namespace heir
}  // namespace mlir
