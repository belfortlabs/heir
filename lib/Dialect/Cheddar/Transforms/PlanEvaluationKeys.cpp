#include "lib/Dialect/Cheddar/Transforms/PlanEvaluationKeys.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "cyclops_planner.h"  // from @heir//bazel/cyclops:planner
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/Cheddar/IR/CheddarOps.h"
#include "lib/Dialect/Cheddar/IR/CheddarTypes.h"
#include "lib/Dialect/ModuleAttributes.h"
#include "lib/Parameters/Cheddar/ParameterFile.h"
#include "lib/Target/Cheddar/CyclopsParameterSet.h"
#include "lib/Target/Cheddar/CyclopsPlanner.h"
#include "lib/Target/Cheddar/MaxPoolCyclopsConfig.h"
#include "lib/Utils/MaxPoolUtils.h"
#include "llvm/include/llvm/ADT/STLExtras.h"            // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/StringSwitch.h"         // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"     // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"             // from @llvm-project

namespace mlir::heir::cheddar {

#define GEN_PASS_DEF_CHEDDARPLANEVALUATIONKEYS
#include "lib/Dialect/Cheddar/Transforms/PlanEvaluationKeys.h.inc"

namespace {

func::FuncOp findClientSetup(ModuleOp module) {
  func::FuncOp found;
  module.walk([&](func::FuncOp func) {
    if (!hasInterfaceRole(func, kClientSetupRole)) return WalkResult::advance();
    found = func;
    return WalkResult::interrupt();
  });
  return found;
}

using Planner = CyclopsPlanner;

// The x mod 1 approximation the attribute describes, on top of Cyclops'
// default: the same resolution the emitted BootParameter performs, so the
// planned keys match the runtime's circuit.
std::optional<cyclops_mod1> toMod1(const Planner& api, EvalModAttr attr) {
  if (!attr) return std::nullopt;
  cyclops_mod1 mod1 = api.cyclops_default_mod1();
  if (StringAttr type = attr.getType()) {
    mod1.type = llvm::StringSwitch<int>(type.getValue())
                    .Case("cos_hk", CYCLOPS_MOD1_COS_HK)
                    .Case("cos_hk_even", CYCLOPS_MOD1_COS_HK_EVEN)
                    .Case("cos_cheby", CYCLOPS_MOD1_COS_CHEBY)
                    .Case("sin_cheby", CYCLOPS_MOD1_SIN_CHEBY)
                    .Case("exp_complex", CYCLOPS_MOD1_EXP_COMPLEX)
                    .Default(mod1.type);
  }
  if (auto degree = attr.getDegree()) mod1.degree = *degree;
  if (auto interval = attr.getInterval()) mod1.interval = *interval;
  if (auto reduction = attr.getLogIntervalReduction())
    mod1.log_interval_reduction = *reduction;
  if (auto invDegree = attr.getInvDegree()) mod1.inv_degree = *invDegree;
  if (StringAttr invType = attr.getInvType())
    mod1.inv_type = invType.getValue() == "cheby"
                        ? CYCLOPS_MOD1_INV_ARCSINE_CHEBY
                        : CYCLOPS_MOD1_INV_ARCSINE_TAYLOR;
  if (FloatAttr invInterval = attr.getInvInterval())
    mod1.inv_interval = invInterval.getValueAsDouble();
  return mod1;
}

// toMod1 for a Cyclops `boot.eval_mod` block read from a parameter file.
std::optional<cyclops_mod1> toMod1(const Planner& api,
                                   const EvalModConfig& config) {
  if (!config.present) return std::nullopt;
  cyclops_mod1 mod1 = api.cyclops_default_mod1();
  if (!config.type.empty()) {
    mod1.type = llvm::StringSwitch<int>(config.type)
                    .Case("cos_hk", CYCLOPS_MOD1_COS_HK)
                    .Case("cos_hk_even", CYCLOPS_MOD1_COS_HK_EVEN)
                    .Case("cos_cheby", CYCLOPS_MOD1_COS_CHEBY)
                    .Case("sin_cheby", CYCLOPS_MOD1_SIN_CHEBY)
                    .Case("exp_complex", CYCLOPS_MOD1_EXP_COMPLEX)
                    .Default(mod1.type);
  }
  if (config.degree >= 0) mod1.degree = config.degree;
  if (config.interval >= 0) mod1.interval = config.interval;
  if (config.logIntervalReduction >= 0)
    mod1.log_interval_reduction = config.logIntervalReduction;
  if (config.invDegree >= 0) mod1.inv_degree = config.invDegree;
  if (!config.invType.empty())
    mod1.inv_type = config.invType == "cheby" ? CYCLOPS_MOD1_INV_ARCSINE_CHEBY
                                              : CYCLOPS_MOD1_INV_ARCSINE_TAYLOR;
  if (config.invInterval >= 0.0) mod1.inv_interval = config.invInterval;
  return mod1;
}

// Cyclops' BootParameter::kDefaultLogMessageRatio, which the emitted client
// falls back to when the bootstrap config gives no ratio.
constexpr int kDefaultLogMessageRatio = 5;

const uint64_t* primesOf(DenseI64ArrayAttr primes) {
  return primes ? reinterpret_cast<const uint64_t*>(primes.asArrayRef().data())
                : nullptr;
}

size_t sizeOf(DenseI64ArrayAttr primes) { return primes ? primes.size() : 0; }

// What cyclops_params_create and its setters take: the Parameter a chain
// describes, read from a #cheddar.parameter_set or from a parameter file.
struct ParamsSpec {
  int64_t logN = 0;
  int64_t logScale = 0;
  int64_t maxLevel = 0;
  SmallVector<int32_t> levels;
  std::vector<uint64_t> mainPrimes;
  std::vector<uint64_t> auxPrimes;
  std::vector<uint64_t> terminalPrimes;
  int32_t additionalBase[2] = {0, 0};
  int defaultNumAux = -1;
  int wordBits = 64;
  std::optional<int64_t> denseHammingWeight;
  std::optional<int64_t> sparseHammingWeight;
  std::optional<double> maxLogPq;
  std::optional<bool> levelSpecificKs;
  std::optional<int64_t> maxKeySwitchAux;
};

std::vector<uint64_t> primeVector(DenseI64ArrayAttr primes) {
  if (!primes) return {};
  return std::vector<uint64_t>(primesOf(primes),
                               primesOf(primes) + sizeOf(primes));
}

ParamsSpec specFrom(ParameterSetAttr parameterSet) {
  ParamsSpec spec;
  spec.logN = parameterSet.getLogN();
  spec.logScale = parameterSet.getLogScale();
  // Cyclops' max encryption level is where a bootstrap's ModRaise lands: the
  // top of the chain, as Cyclops' own parameter loader sets it for a ring
  // that bootstraps.
  spec.maxLevel = parameterSet.getMaxLevel();
  for (auto [numMain, numTerminal] : parameterSet.getLevelPairs())
    spec.levels.append(
        {static_cast<int32_t>(numMain), static_cast<int32_t>(numTerminal)});
  spec.mainPrimes = primeVector(parameterSet.getMainPrimes());
  spec.auxPrimes = primeVector(parameterSet.getAuxPrimes());
  spec.terminalPrimes = primeVector(parameterSet.getTerminalPrimes());
  auto [baseMain, baseTerminal] = parameterSet.getAdditionalBasePair();
  spec.additionalBase[0] = static_cast<int32_t>(baseMain);
  spec.additionalBase[1] = static_cast<int32_t>(baseTerminal);
  spec.defaultNumAux =
      static_cast<int>(parameterSet.getDefaultNumAux().value_or(-1));
  spec.wordBits = static_cast<int>(parameterSet.getWordBitsOrDefault());
  if (auto weight = parameterSet.getDenseHammingWeight())
    spec.denseHammingWeight = *weight;
  if (auto weight = parameterSet.getSparseHammingWeight())
    spec.sparseHammingWeight = *weight;
  if (FloatAttr budget = parameterSet.getMaxLogPq())
    spec.maxLogPq = budget.getValueAsDouble();
  if (BoolAttr levelSpecific = parameterSet.getLevelSpecificKs())
    spec.levelSpecificKs = levelSpecific.getValue();
  if (auto cap = parameterSet.getMaxKeySwitchAux()) spec.maxKeySwitchAux = *cap;
  return spec;
}

// The bootstrapping ring of a parameter file with its whole chain, as
// generate-param-ckks imports it for a bootstrapping program.
ParamsSpec specFrom(const ParameterFile& file, const RingProfile& profile) {
  ParamsSpec spec;
  spec.logN = profile.logDegree;
  spec.logScale = file.logDefaultScale;
  spec.maxLevel = static_cast<int64_t>(file.levels.size()) - 1;
  for (const LevelLayout& level : file.levels)
    spec.levels.append({level.numMain, level.numTerminal});
  spec.mainPrimes = file.mainPrimes;
  spec.auxPrimes = file.auxPrimes;
  spec.terminalPrimes = file.terminalPrimes;
  spec.additionalBase[0] = file.additionalBase.numMain;
  spec.additionalBase[1] = file.additionalBase.numTerminal;
  spec.defaultNumAux = file.defaultNumAux;
  spec.wordBits = file.wordBits();
  spec.denseHammingWeight = profile.hammingWeight;
  spec.sparseHammingWeight = file.boot->sparseHammingWeight;
  if (profile.maxLogPq > 0.0) spec.maxLogPq = profile.maxLogPq;
  spec.levelSpecificKs = file.levelSpecificKs;
  if (file.maxKeySwitchAux >= 0) spec.maxKeySwitchAux = file.maxKeySwitchAux;
  return spec;
}

using ParamsPtr = std::unique_ptr<cyclops_params, void (*)(cyclops_params*)>;
using RequestPtr =
    std::unique_ptr<cyclops_evk_request, void (*)(cyclops_evk_request*)>;

// The keys a request holds, as the 5-tuples of cheddar.evaluation_keys.
FailureOr<SmallVector<int64_t>> flattenKeys(
    func::FuncOp setup, const Planner& api,
    const cyclops_evk_request* request) {
  SmallVector<cyclops_key> keys(
      api.cyclops_evk_request_keys(request, nullptr, 0));
  api.cyclops_evk_request_keys(request, keys.data(), keys.size());
  SmallVector<int64_t> flattened;
  for (const cyclops_key& key : keys) {
    // The generated key request cannot ask for these variants, and none of
    // the planner calls requests them.
    if (key.conjugate || key.rotated_operand) {
      setup.emitOpError() << "the Cyclops planner requested a "
                          << (key.conjugate ? "conjugate rotation"
                                            : "rotated-operand")
                          << " key, which HEIR cannot emit";
      return failure();
    }
    flattened.append({key.family, key.rotation, key.level, key.key_mode,
                      key.required_num_aux});
  }
  return flattened;
}

struct PlanEvaluationKeysPass
    : impl::CheddarPlanEvaluationKeysBase<PlanEvaluationKeysPass> {
  using CheddarPlanEvaluationKeysBase::CheddarPlanEvaluationKeysBase;

  // Plans the keys of the 2-D max pool that `shape` (an entry of
  // kMaxPoolKeysAttrName) describes, as for a 1-D pool: the pool with its
  // output level pinned to HEIR's level drop, at this program's input and
  // bootstrap end levels.
  LogicalResult planMaxPool2dKeys(func::FuncOp setup, const Planner& api,
                                  cyclops_evk_request* request,
                                  const cyclops_params* params,
                                  BootstrapConfigAttr bootstrapConfig,
                                  int ratio,
                                  const std::optional<cyclops_mod1>& mod1,
                                  size_t index, DictionaryAttr shape) {
    if (!api.maxPool2dError.empty()) {
      return setup.emitOpError()
             << "planning the keys of a 2-D max pool needs libcyclops_planner "
                "with the MaxPool2d functions: "
             << api.maxPool2dError;
    }
    auto field = [&](StringRef name) -> IntegerAttr {
      return shape.getAs<IntegerAttr>(name);
    };
    auto valueBound = shape.getAs<FloatAttr>("value_bound");
    for (StringRef name : {"num_slots", "channels", "height", "width",
                           "kernel_height", "kernel_width", "stride", "padding",
                           "dilation", "level", "level_consumption"}) {
      if (!field(name) || !valueBound) {
        return setup.emitOpError()
               << kMaxPoolKeysAttrName << " entry " << index
               << " is missing a field; run cheddar-configure-crypto-context "
                  "first";
      }
    }
    std::optional<cyclops_max_pool_2d_config> config = toCyclopsMaxPool2dConfig(
        api,
        MaxPool2dShape{field("num_slots").getInt(), field("channels").getInt(),
                       field("height").getInt(), field("width").getInt(),
                       field("kernel_height").getInt(),
                       field("kernel_width").getInt(), field("stride").getInt(),
                       field("padding").getInt(), field("dilation").getInt(),
                       valueBound.getValueAsDouble()});
    if (!config) {
      return setup.emitOpError() << kMaxPoolKeysAttrName << " entry " << index
                                 << " does not fit a Cyclops MaxPool2dConfig";
    }
    int level = field("level").getInt();
    int levelConsumption = field("level_consumption").getInt();
    config->output_level = level - levelConsumption;
    char* error = nullptr;
    // The emitter hard-codes the imaginary-removing variant, and its
    // BootParameter has the default circuit and no EvalRound+ bypass.
    if (api.cyclops_add_max_pool_2d_circuit_required_keys(
            request, params, &*config, level, bootstrapConfig.getNumCtsLevels(),
            bootstrapConfig.getNumStcLevels(), ratio, mod1 ? &*mod1 : nullptr,
            CYCLOPS_BOOT_CIRCUIT_C2S_FIRST, /*bypass=*/nullptr,
            /*num_bypass_phases=*/0, CYCLOPS_BOOT_VARIANT_IMAGINARY_REMOVING,
            CYCLOPS_KEY_MODE_INHERIT, &error) != 0) {
      setup.emitOpError() << "cannot plan the evaluation keys of max pool "
                          << index << " from input level " << level
                          << " to output level " << level - levelConsumption
                          << ": " << (error ? error : "out of memory");
      api.cyclops_free_error(error);
      return failure();
    }
    return success();
  }

  // The planner's mirror of the Parameter `spec` describes; null after an
  // error is reported.
  ParamsPtr createParams(func::FuncOp setup, const Planner& api,
                         const ParamsSpec& spec) {
    char* error = nullptr;
    auto failed = [&](bool ok) {
      if (ok) return false;
      setup.emitOpError() << "Cyclops key planning failed: "
                          << (error ? error : "out of memory");
      api.cyclops_free_error(error);
      return true;
    };
    auto data = [](const std::vector<uint64_t>& primes) {
      return primes.empty() ? nullptr : primes.data();
    };
    ParamsPtr params(
        api.cyclops_params_create(
            spec.logN, static_cast<double>(uint64_t{1} << spec.logScale),
            spec.maxLevel, spec.levels.data(), spec.levels.size() / 2,
            data(spec.mainPrimes), spec.mainPrimes.size(), data(spec.auxPrimes),
            spec.auxPrimes.size(), data(spec.terminalPrimes),
            spec.terminalPrimes.size(), spec.additionalBase, spec.defaultNumAux,
            CYCLOPS_RING_STANDARD, spec.wordBits, &error),
        api.cyclops_params_free);
    if (failed(params != nullptr)) return ParamsPtr(nullptr, nullptr);
    // The dense weight goes first: the sparse one must stay below it.
    if ((spec.denseHammingWeight &&
         failed(api.cyclops_params_set_dense_hamming_weight(
                    params.get(), *spec.denseHammingWeight, &error) == 0)) ||
        (spec.sparseHammingWeight &&
         failed(api.cyclops_params_set_sparse_hamming_weight(
                    params.get(), *spec.sparseHammingWeight, &error) == 0)) ||
        (spec.maxLogPq &&
         failed(api.cyclops_params_set_max_log_pq(params.get(), *spec.maxLogPq,
                                                  &error) == 0)) ||
        (spec.levelSpecificKs &&
         failed(api.cyclops_params_set_level_specific_ks(
                    params.get(), *spec.levelSpecificKs, &error) == 0)) ||
        (spec.maxKeySwitchAux &&
         failed(api.cyclops_params_set_max_key_switch_aux(
                    params.get(), *spec.maxKeySwitchAux, &error) == 0)))
      return ParamsPtr(nullptr, nullptr);
    return params;
  }

  // The keys of the bootstrap landing at `level` through the family's profile
  // for it, which BootContext::GetOutputLevelProfile builds on its own
  // Parameter: the chain the profile lays out, keyed in that chain's levels,
  // with the profile's own split, message ratio and x mod 1.
  FailureOr<SmallVector<int64_t>> planBootstrapProfileKeys(
      func::FuncOp setup, const Planner& api, ParameterFamilyAttr family,
      int64_t level, int64_t numSlots) {
    if (!api.bootstrapFamilyError.empty()) {
      setup.emitOpError() << "planning the keys of a bootstrap to a lower "
                             "level needs libcyclops_planner with the "
                             "bootstrap-family functions: "
                          << api.bootstrapFamilyError;
      return failure();
    }
    std::string profile = bootstrapProfileName(level);
    llvm::Expected<std::string> expanded =
        expandCyclopsParameterSet(family.getDefinition().getValue(), profile);
    if (!expanded) {
      setup.emitOpError() << llvm::toString(expanded.takeError());
      return failure();
    }
    llvm::Expected<ParameterFile> file =
        ParameterFile::parse(*expanded, profile);
    if (!file) {
      setup.emitOpError() << "cannot read the chain of bootstrap profile "
                          << profile << ": "
                          << llvm::toString(file.takeError());
      return failure();
    }
    if (!file->boot || file->profiles.empty() ||
        !file->hasBootstrap(file->profiles.back())) {
      setup.emitOpError() << "bootstrap profile " << profile
                          << " expands to a chain without a bootstrap";
      return failure();
    }
    const BootstrapConfig& boot = *file->boot;
    if (boot.endLevel != level) {
      setup.emitOpError() << "bootstrap profile " << profile
                          << " lands at level " << boot.endLevel;
      return failure();
    }
    ParamsPtr params =
        createParams(setup, api, specFrom(*file, file->profiles.back()));
    if (!params) return failure();
    RequestPtr request(api.cyclops_evk_request_create(),
                       api.cyclops_evk_request_free);
    char* error = nullptr;
    // BootParameter::FromParameterFile's ratio: the profile's, else Cyclops'
    // default.
    int ratio = boot.logMessageRatio > 0 ? boot.logMessageRatio
                                         : kDefaultLogMessageRatio;
    std::optional<cyclops_mod1> mod1 = toMod1(api, boot.evalMod);
    // The built-in profiles below another one run the C2S-first circuit
    // without an EvalRound+ bypass (parseCyclops rejects others), and the
    // emitter prepares the imaginary-removing variant.
    if (!request ||
        api.cyclops_add_bootstrap_circuit_required_rotations(
            request.get(), params.get(), boot.numCtsLevels, boot.numStcLevels,
            ratio, mod1 ? &*mod1 : nullptr, CYCLOPS_BOOT_CIRCUIT_C2S_FIRST,
            /*bypass=*/nullptr, /*num_bypass_phases=*/0, numSlots,
            CYCLOPS_BOOT_VARIANT_IMAGINARY_REMOVING, CYCLOPS_KEY_MODE_INHERIT,
            &error) != 0) {
      setup.emitOpError() << "cannot plan the keys of bootstrap profile "
                          << profile << ": "
                          << (error ? error : "out of memory");
      api.cyclops_free_error(error);
      return failure();
    }
    return flattenKeys(setup, api, request.get());
  }

  // Resolves the recorded key requirements against the runtime's own planner,
  // with a Parameter built exactly as the emitted client constructs it.
  LogicalResult plan(func::FuncOp setup, MakeParameterOp parameterOp,
                     DenseI64ArrayAttr rotationKeys,
                     DenseI64ArrayAttr multiplicationKeys, ArrayAttr shapes,
                     IntegerAttr bootstrapSlots,
                     BootstrapConfigAttr bootstrapConfig, ArrayAttr maxPools) {
    ParameterSetAttr parameterSet = parameterOp.getParameterSet();
    const Planner& api = getCyclopsPlanner();
    if (!api.error.empty())
      return setup.emitOpError()
             << "Cyclops key planning needs libcyclops_planner on the library "
                "path: "
             << api.error;
    char* error = nullptr;
    // Reports a failed planner call; NULL error means allocation failed.
    auto failed = [&](bool ok) {
      if (ok) return false;
      setup.emitOpError() << "Cyclops key planning failed: "
                          << (error ? error : "out of memory");
      api.cyclops_free_error(error);
      return true;
    };

    ParamsPtr params = createParams(setup, api, specFrom(parameterSet));
    if (!params) return failure();

    std::unique_ptr<cyclops_evk_request, decltype(&cyclops_evk_request_free)>
        request(api.cyclops_evk_request_create(), api.cyclops_evk_request_free);
    if (failed(request != nullptr)) return failure();
    ArrayRef<int64_t> pairs = rotationKeys.asArrayRef();
    for (size_t i = 0; i + 1 < pairs.size(); i += 2)
      if (failed(api.cyclops_evk_request_add_request(
                     request.get(), pairs[i], pairs[i + 1],
                     CYCLOPS_KEY_MODE_INHERIT, -1, &error) == 0))
        return failure();
    // Default-preferred: the client satisfies these with the default
    // multiplication key where the ring's budget holds one, and builds a key
    // for the level otherwise.
    if (multiplicationKeys)
      for (int64_t level : multiplicationKeys.asArrayRef())
        if (failed(api.cyclops_evk_request_request_multiplication_key(
                       request.get(), level, CYCLOPS_KEY_MODE_DEFAULT, -1,
                       &error) == 0))
          return failure();

    if (shapes) {
      for (auto [index, attr] : llvm::enumerate(shapes)) {
        auto shape = dyn_cast<DictionaryAttr>(attr);
        auto indices =
            shape ? shape.getAs<DenseI32ArrayAttr>("indices") : nullptr;
        auto width = shape ? shape.getAs<IntegerAttr>("width") : nullptr;
        auto level = shape ? shape.getAs<IntegerAttr>("level") : nullptr;
        auto bs = shape ? shape.getAs<IntegerAttr>("bs") : nullptr;
        auto gs = shape ? shape.getAs<IntegerAttr>("gs") : nullptr;
        if (!indices || !width || !level || !bs || !gs) {
          return setup.emitOpError()
                 << kLinearTransformKeysAttrName << " entry " << index
                 << " is missing a field; run cheddar-configure-crypto-context "
                    "first";
        }
        for (StringRef field : {"width", "level", "bs", "gs"}) {
          if (!shape.getAs<IntegerAttr>(field).getType().isInteger(64)) {
            return setup.emitOpError()
                   << kLinearTransformKeysAttrName << " entry " << index
                   << " requires an i64 " << field << " field";
          }
        }
        auto diagonals = indices.asArrayRef();
        if (failed(api.cyclops_add_linear_transform_required_keys(
                       request.get(), params.get(), width.getInt(),
                       diagonals.data(), diagonals.size(), level.getInt(),
                       bs.getInt(), gs.getInt(), CYCLOPS_KEY_MODE_INHERIT,
                       &error) == 0))
          return failure();
      }
    }

    // The bootstrap parameters, shared by the bootstraps and the max pools.
    int ratio = kDefaultLogMessageRatio;
    std::optional<cyclops_mod1> mod1;
    if (bootstrapSlots) {
      ratio = bootstrapConfig.getLogMessageRatio().value_or(
          kDefaultLogMessageRatio);
      mod1 = toMod1(api, bootstrapConfig.getEvalMod());
      int evalModLevels = 0;
      if (failed(api.cyclops_mod1_depth(mod1 ? &*mod1 : nullptr, ratio,
                                        &evalModLevels, &error) == 0))
        return failure();
      if (evalModLevels != bootstrapConfig.getNumEvalModLevels()) {
        return setup.emitOpError()
               << "the EvalMod approximation consumes " << evalModLevels
               << " levels, but the bootstrap config reserves "
               << bootstrapConfig.getNumEvalModLevels();
      }
    }
    // A bootstrap that lands below the profile's output level runs on its own
    // Parameter and takes its keys from a bootstrap plan below. The program's
    // own bootstrap keys serve the remaining bootstraps and the max pools.
    bool usesMainBootstrap = false;
    setup->getParentOfType<ModuleOp>().walk([&](Operation* op) {
      auto boot = dyn_cast<BootOp>(op);
      if ((boot && !boot.getLevel()) || isa<ApplyPreparedMaxPoolOp>(op)) {
        usesMainBootstrap = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (bootstrapSlots && usesMainBootstrap) {
      // The emitter hard-codes the imaginary-removing variant.
      if (failed(api.cyclops_add_bootstrap_required_rotations(
                     request.get(), params.get(),
                     bootstrapConfig.getNumCtsLevels(),
                     bootstrapConfig.getNumStcLevels(), ratio,
                     mod1 ? &*mod1 : nullptr, bootstrapSlots.getInt(),
                     CYCLOPS_BOOT_VARIANT_IMAGINARY_REMOVING,
                     CYCLOPS_KEY_MODE_INHERIT, &error) == 0))
        return failure();
    }

    if (maxPools && !maxPools.empty()) {
      if (!bootstrapSlots) {
        return setup.emitOpError()
               << kMaxPoolKeysAttrName
               << " requires the bootstrap planning attributes";
      }
      for (auto [index, attr] : llvm::enumerate(maxPools)) {
        auto shape = dyn_cast<DictionaryAttr>(attr);
        auto field = [&](StringRef name) -> IntegerAttr {
          return shape ? shape.getAs<IntegerAttr>(name) : nullptr;
        };
        // runOnOperation checked the kind.
        if (shape.getAs<StringAttr>(kMaxPoolKindFieldName).getValue() ==
            kMaxPool2dKind) {
          // `failed` is the planner-call lambda here.
          if (mlir::failed(planMaxPool2dKeys(setup, api, request.get(),
                                             params.get(), bootstrapConfig,
                                             ratio, mod1, index, shape)))
            return failure();
          continue;
        }
        if (!api.maxPoolError.empty()) {
          return setup.emitOpError()
                 << "planning the keys of a max pool needs libcyclops_planner "
                    "with the MaxPool functions: "
                 << api.maxPoolError;
        }
        auto ceilMode = shape ? shape.getAs<BoolAttr>("ceil_mode") : nullptr;
        auto valueBound =
            shape ? shape.getAs<FloatAttr>("value_bound") : nullptr;
        if (!field("num_slots") || !field("input_length") ||
            !field("window_size") || !field("stride") || !field("dilation") ||
            !field("level") || !field("level_consumption") || !ceilMode ||
            !valueBound) {
          return setup.emitOpError()
                 << kMaxPoolKeysAttrName << " entry " << index
                 << " is missing a field; run cheddar-configure-crypto-context "
                    "first";
        }
        std::optional<cyclops_max_pool_config> config = toCyclopsMaxPoolConfig(
            api, {field("num_slots").getInt(), field("input_length").getInt(),
                  field("window_size").getInt(), field("stride").getInt(),
                  field("dilation").getInt(), ceilMode.getValue(),
                  valueBound.getValueAsDouble()});
        if (!config) {
          return setup.emitOpError()
                 << kMaxPoolKeysAttrName << " entry " << index
                 << " does not fit a Cyclops MaxPoolConfig";
        }
        // HEIR plans one level drop for each pool, and the generated code pins
        // the output level to it (getMaxPoolRequirements). Plan the keys of
        // that pinned pool, at this program's input and bootstrap end levels.
        int level = field("level").getInt();
        int levelConsumption = field("level_consumption").getInt();
        config->output_level = level - levelConsumption;
        // The emitter hard-codes the imaginary-removing variant, and its
        // BootParameter has the default circuit and no EvalRound+ bypass.
        if (api.cyclops_add_max_pool_circuit_required_keys(
                request.get(), params.get(), &*config, level,
                bootstrapConfig.getNumCtsLevels(),
                bootstrapConfig.getNumStcLevels(), ratio,
                mod1 ? &*mod1 : nullptr, CYCLOPS_BOOT_CIRCUIT_C2S_FIRST,
                /*bypass=*/nullptr, /*num_bypass_phases=*/0,
                CYCLOPS_BOOT_VARIANT_IMAGINARY_REMOVING,
                CYCLOPS_KEY_MODE_INHERIT, &error) != 0) {
          setup.emitOpError() << "cannot plan the evaluation keys of max pool "
                              << index << " from input level " << level
                              << " to output level " << level - levelConsumption
                              << ": " << (error ? error : "out of memory");
          api.cyclops_free_error(error);
          return failure();
        }
      }
    }

    FailureOr<SmallVector<int64_t>> flattened =
        flattenKeys(setup, api, request.get());
    if (mlir::failed(flattened)) return failure();

    OpBuilder builder(setup.getContext());
    setup->setAttr(kEvaluationKeysAttrName,
                   builder.getDenseI64ArrayAttr(*flattened));

    // The bootstraps landing below the profile's output level run on
    // Parameters of their own, whose keys the client prepares as bootstrap
    // plans (UserInterface::PrepareBootstrapPlanKeys).
    ParameterFamilyAttr family = parameterOp.getFamilyAttr();
    if (!family || family.getOutputLevels().empty()) return success();
    if (!bootstrapSlots) {
      return setup.emitOpError()
             << "bootstraps to lower levels require the bootstrap planning "
                "attributes";
    }
    SmallVector<Attribute> plans;
    for (int64_t level : family.getOutputLevels().asArrayRef()) {
      FailureOr<SmallVector<int64_t>> keys = planBootstrapProfileKeys(
          setup, api, family, level, bootstrapSlots.getInt());
      if (mlir::failed(keys)) return failure();
      plans.push_back(builder.getDictionaryAttr(
          {builder.getNamedAttr("level", builder.getI64IntegerAttr(level)),
           builder.getNamedAttr("keys", builder.getDenseI64ArrayAttr(*keys))}));
    }
    setup->setAttr(kBootstrapPlanKeysAttrName, builder.getArrayAttr(plans));
    return success();
  }

  void runOnOperation() override {
    auto module = cast<ModuleOp>(getOperation());
    func::FuncOp setup = findClientSetup(module);
    if (!setup) return;
    const StringRef planningAttrs[] = {
        kRotationKeysAttrName,        kMultiplicationKeysAttrName,
        kLinearTransformKeysAttrName, kBootstrapSlotsAttrName,
        kBootstrapConfigAttrName,     kMaxPoolKeysAttrName};
    if (llvm::none_of(planningAttrs,
                      [&](StringRef name) { return setup->hasAttr(name); }))
      return;

    auto rotationKeys =
        setup->getAttrOfType<DenseI64ArrayAttr>(kRotationKeysAttrName);
    if (!rotationKeys || rotationKeys.size() % 2 != 0) {
      setup.emitOpError()
          << kRotationKeysAttrName
          << " must be a dense i64 array of (distance, level) pairs";
      return signalPassFailure();
    }
    auto multiplicationKeys =
        setup->getAttrOfType<DenseI64ArrayAttr>(kMultiplicationKeysAttrName);
    if (setup->hasAttr(kMultiplicationKeysAttrName) && !multiplicationKeys) {
      setup.emitOpError() << kMultiplicationKeysAttrName
                          << " must be a dense i64 array of levels";
      return signalPassFailure();
    }
    auto shapes = setup->getAttrOfType<ArrayAttr>(kLinearTransformKeysAttrName);
    if (setup->hasAttr(kLinearTransformKeysAttrName) && !shapes) {
      setup.emitOpError() << kLinearTransformKeysAttrName
                          << " must be an array";
      return signalPassFailure();
    }
    auto maxPools = setup->getAttrOfType<ArrayAttr>(kMaxPoolKeysAttrName);
    if (setup->hasAttr(kMaxPoolKeysAttrName) && !maxPools) {
      setup.emitOpError() << kMaxPoolKeysAttrName << " must be an array";
      return signalPassFailure();
    }
    for (auto [index, attr] : llvm::enumerate(
             maxPools ? maxPools.getValue() : ArrayRef<Attribute>{})) {
      auto shape = dyn_cast<DictionaryAttr>(attr);
      auto kind =
          shape ? shape.getAs<StringAttr>(kMaxPoolKindFieldName) : nullptr;
      if (!kind || (kind.getValue() != kMaxPoolKind &&
                    kind.getValue() != kMaxPool2dKind)) {
        setup.emitOpError()
            << kMaxPoolKeysAttrName << " entry " << index << " has no "
            << kMaxPoolKindFieldName << " " << kMaxPoolKind << " or "
            << kMaxPool2dKind << "; run cheddar-configure-crypto-context first";
        return signalPassFailure();
      }
    }
    auto bootstrapSlots =
        setup->getAttrOfType<IntegerAttr>(kBootstrapSlotsAttrName);
    auto bootstrapConfig =
        setup->getAttrOfType<BootstrapConfigAttr>(kBootstrapConfigAttrName);
    if (setup->hasAttr(kBootstrapSlotsAttrName) ||
        setup->hasAttr(kBootstrapConfigAttrName)) {
      if (!bootstrapSlots || !bootstrapSlots.getType().isInteger(64)) {
        setup.emitOpError() << kBootstrapSlotsAttrName
                            << " must be i64 when planning bootstrap keys";
        return signalPassFailure();
      }
      if (!bootstrapConfig) {
        setup.emitOpError() << kBootstrapConfigAttrName
                            << " must be a #cheddar.bootstrap_config when "
                               "planning bootstrap keys";
        return signalPassFailure();
      }
    }

    MakeParameterOp parameterOp;
    setup.walk([&](MakeParameterOp op) {
      parameterOp = op;
      return WalkResult::interrupt();
    });
    if (!parameterOp) {
      setup.emitOpError(
          "has no cheddar.make_parameter, so its scheme "
          "parameters are unknown");
      return signalPassFailure();
    }
    ParameterSetAttr parameterSet = parameterOp.getParameterSet();
    if (parameterSet.getAuxPrimes().empty()) {
      parameterOp.emitOpError(
          "requires at least one auxiliary prime for Cyclops key planning");
      return signalPassFailure();
    }

    if (failed(plan(setup, parameterOp, rotationKeys, multiplicationKeys,
                    shapes, bootstrapSlots, bootstrapConfig, maxPools)))
      return signalPassFailure();
    for (StringRef name : planningAttrs) setup->removeAttr(name);
  }
};

}  // namespace
}  // namespace mlir::heir::cheddar
