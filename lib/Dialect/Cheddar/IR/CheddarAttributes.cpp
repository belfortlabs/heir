#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "llvm/include/llvm/ADT/ArrayRef.h"           // from @llvm-project
#include "llvm/include/llvm/ADT/STLExtras.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"        // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"   // from @llvm-project
#include "mlir/include/mlir/IR/Diagnostics.h"         // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"           // from @llvm-project
#include "mlir/include/mlir/Support/LogicalResult.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

LogicalResult EvalModAttr::verify(
    llvm::function_ref<InFlightDiagnostic()> emitError, StringAttr type,
    std::optional<int64_t> degree, std::optional<int64_t> interval,
    std::optional<int64_t> logIntervalReduction,
    std::optional<int64_t> invDegree, StringAttr invType,
    FloatAttr invInterval) {
  if (type && !llvm::is_contained(kEvalModTypes, type.getValue()))
    return emitError() << "unknown eval_mod type '" << type.getValue()
                       << "'; expected one of cos_hk, cos_hk_even, "
                          "cos_cheby, sin_cheby, exp_complex";
  if (degree && *degree <= 0)
    return emitError() << "eval_mod degree must be positive";
  if (interval && *interval <= 0)
    return emitError() << "eval_mod interval must be positive";
  if (logIntervalReduction && *logIntervalReduction < 0)
    return emitError() << "eval_mod logIntervalReduction must be non-negative";
  if (invDegree && (*invDegree < 0 || (*invDegree > 0 && *invDegree % 2 == 0)))
    return emitError() << "eval_mod invDegree must be zero or odd";
  if (invType && !llvm::is_contained(kEvalModInvTypes, invType.getValue()))
    return emitError() << "unknown eval_mod invType '" << invType.getValue()
                       << "'; expected taylor or cheby";
  if (invInterval && invInterval.getValueAsDouble() < 0.0)
    return emitError() << "eval_mod invInterval must be non-negative";
  return success();
}

LogicalResult BootstrapConfigAttr::verify(
    llvm::function_ref<InFlightDiagnostic()> emitError, int64_t numCtsLevels,
    int64_t numStcLevels, int64_t numEvalModLevels,
    std::optional<int64_t> logMessageRatio, EvalModAttr evalMod) {
  if (numCtsLevels < 0 || numStcLevels < 0 || numEvalModLevels < 0)
    return emitError() << "bootstrap level counts must be non-negative";
  if (logMessageRatio && *logMessageRatio <= 0)
    return emitError() << "bootstrap logMessageRatio must be positive";
  return success();
}

LogicalResult ParameterSetAttr::verify(
    function_ref<InFlightDiagnostic()> emitError, int logN, int logScale,
    DenseI64ArrayAttr mainPrimes, DenseI64ArrayAttr auxPrimes,
    DenseI64ArrayAttr terminalPrimes, DenseI32ArrayAttr levelConfig,
    std::optional<int> wordBits, std::optional<int> defaultEncryptionLevel,
    DenseI32ArrayAttr additionalBase, std::optional<int64_t> defaultNumAux,
    BoolAttr levelSpecificKs, std::optional<int64_t> maxKeySwitchAux,
    FloatAttr maxLogPq, std::optional<int> denseHammingWeight,
    std::optional<int> sparseHammingWeight, bool boot,
    std::optional<int> numCtsLevels, std::optional<int> numStcLevels) {
  if (logN <= 0) {
    return emitError() << "logN must be positive, got " << logN;
  }
  if (logScale <= 0) {
    return emitError() << "logScale must be positive, got " << logScale;
  }
  if (!mainPrimes || mainPrimes.empty()) {
    return emitError() << "mainPrimes must not be empty";
  }
  if (!auxPrimes || auxPrimes.empty()) {
    return emitError() << "auxPrimes must not be empty";
  }

  if (levelConfig) {
    ArrayRef<int32_t> levels = levelConfig.asArrayRef();
    if (levels.empty()) {
      return emitError() << "levelConfig must not be empty when provided";
    }
    if (levels.size() % 2 != 0) {
      return emitError() << "levelConfig size must be even, got "
                         << levels.size();
    }
    int64_t maxMain = mainPrimes.size();
    int64_t maxTerm = terminalPrimes ? terminalPrimes.size() : 0;
    for (size_t i = 0; i < levels.size(); i += 2) {
      int32_t numMain = levels[i];
      int32_t numTerm = levels[i + 1];
      if (numMain < 0 || numMain > maxMain) {
        return emitError() << "numMain at level " << (i / 2) << " (" << numMain
                           << ") must be in range [0, " << maxMain << "]";
      }
      if (numTerm < 0 || numTerm > maxTerm) {
        return emitError() << "numTerminal at level " << (i / 2) << " ("
                           << numTerm << ") must be in range [0, " << maxTerm
                           << "]";
      }
    }
    // levelConfig has one entry per level from 0 up to the max level, so the
    // default encryption level must index into it.
    int64_t numLevels = levels.size() / 2;
    if (defaultEncryptionLevel.has_value() &&
        (*defaultEncryptionLevel < 0 || *defaultEncryptionLevel >= numLevels)) {
      return emitError() << "defaultEncryptionLevel ("
                         << *defaultEncryptionLevel << ") must be in range [0, "
                         << numLevels << ") given levelConfig with "
                         << numLevels << " levels";
    }
  }

  if (additionalBase && additionalBase.size() != 2) {
    return emitError() << "additionalBase must have exactly 2 elements, got "
                       << additionalBase.size();
  }

  if (wordBits.has_value() && *wordBits != 32 && *wordBits != 64) {
    return emitError() << "wordBits must be 32 or 64, got " << *wordBits;
  }

  if (boot) {
    if (!numCtsLevels.has_value()) {
      return emitError() << "numCtsLevels is required when boot is true";
    }
    if (!numStcLevels.has_value()) {
      return emitError() << "numStcLevels is required when boot is true";
    }
  }

  // The checks below come with the key-switching policy fields and the
  // level-layout helpers: they reject what a runtime Parameter cannot be built
  // from.
  if (logScale >= 64) return emitError() << "logScale must be in [0, 63]";
  int64_t bits = wordBits.value_or(64);
  for (DenseI64ArrayAttr primes : {mainPrimes, auxPrimes, terminalPrimes}) {
    if (!primes) continue;
    for (int64_t prime : primes.asArrayRef()) {
      // The runtime keeps one spare bit below the word width.
      if (prime <= 0 || (bits == 32 && prime >= (int64_t{1} << 31)))
        return emitError() << "prime " << prime << " does not fit "
                           << (bits - 1) << " bits";
    }
  }
  int64_t numTerminal = terminalPrimes ? terminalPrimes.size() : 0;
  int64_t numLevels = mainPrimes.size();
  if (levelConfig) {
    // A level layout that does not grow with the level is accepted here; the
    // conversion to ckks.scheme_param rejects it.
    numLevels = levelConfig.size() / 2;
  } else if (numTerminal != 0) {
    return emitError() << "terminal primes need a levelConfig that places them";
  }
  if (defaultEncryptionLevel &&
      (*defaultEncryptionLevel < 0 || *defaultEncryptionLevel >= numLevels))
    return emitError() << "defaultEncryptionLevel " << *defaultEncryptionLevel
                       << " is outside the " << numLevels << "-level chain";
  if (additionalBase && (additionalBase[0] < 0 || additionalBase[1] < 0))
    return emitError() << "additionalBase counts must be non-negative";
  if (defaultNumAux &&
      (*defaultNumAux < 1 || *defaultNumAux > auxPrimes.size()))
    return emitError() << "defaultNumAux must be in [1, number of aux primes]";
  if (maxKeySwitchAux && *maxKeySwitchAux < 1)
    return emitError() << "maxKeySwitchAux must be positive";
  if (maxLogPq && maxLogPq.getValueAsDouble() <= 0.0)
    return emitError() << "maxLogPq must be positive";
  if (denseHammingWeight && *denseHammingWeight <= 0)
    return emitError() << "denseHammingWeight must be positive";
  if (sparseHammingWeight && *sparseHammingWeight <= 0)
    return emitError() << "sparseHammingWeight must be positive";
  if (denseHammingWeight && sparseHammingWeight &&
      *sparseHammingWeight > *denseHammingWeight)
    return emitError() << "sparseHammingWeight exceeds denseHammingWeight";

  return success();
}

int64_t ParameterSetAttr::getWordBitsOrDefault() const {
  return getWordBits().value_or(64);
}

llvm::SmallVector<std::pair<int64_t, int64_t>> ParameterSetAttr::getLevelPairs()
    const {
  llvm::SmallVector<std::pair<int64_t, int64_t>> pairs;
  if (DenseI32ArrayAttr config = getLevelConfig()) {
    for (int64_t i = 0; i + 1 < config.size(); i += 2)
      pairs.emplace_back(config[i], config[i + 1]);
    return pairs;
  }
  for (int64_t level = 0; level < getMainPrimes().size(); ++level)
    pairs.emplace_back(level + 1, 0);
  return pairs;
}

int64_t ParameterSetAttr::getMaxLevel() const {
  if (DenseI32ArrayAttr config = getLevelConfig()) return config.size() / 2 - 1;
  return getMainPrimes().size() - 1;
}

int64_t ParameterSetAttr::getDefaultEncryptionLevelOrDefault() const {
  return getDefaultEncryptionLevel().value_or(getMaxLevel());
}

std::pair<int64_t, int64_t> ParameterSetAttr::getAdditionalBasePair() const {
  if (DenseI32ArrayAttr base = getAdditionalBase()) return {base[0], base[1]};
  return {0, 0};
}

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir
