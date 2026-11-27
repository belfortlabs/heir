#ifndef LIB_DIALECT_CHEDDAR_IR_CHEDDARATTRIBUTES_TD_
#define LIB_DIALECT_CHEDDAR_IR_CHEDDARATTRIBUTES_TD_

include "lib/Dialect/Cheddar/IR/CheddarDialect.td"
include "lib/Dialect/CommonConstraints.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/DialectBase.td"
include "mlir/IR/OpBase.td"

class Cheddar_Attribute<string attrName, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<Cheddar_Dialect, attrName, traits> {
  let mnemonic = attrMnemonic;
  let assemblyFormat = "`<` struct(params) `>`";
}

def Cheddar_EvalModAttr : Cheddar_Attribute<"EvalMod", "eval_mod"> {
  let summary = "The homomorphic x mod 1 approximation a bootstrap evaluates";
  let description = [{
    The fields of Cyclops' `Mod1ParametersLiteral` a parameter file may set
    (its `boot.eval_mod` block). A field that is not set keeps the value of
    Cyclops' default approximation (`BootParameter::DefaultMod1`), so an
    attribute only names what it changes, exactly like the file does.

    `type` is one of `cos_hk`, `cos_hk_even`, `cos_cheby`, `sin_cheby` and
    `exp_complex`; `invType` one of `taylor` and `cheby`. `invDegree` is the
    degree of the arcsine correction (0 for none; odd otherwise).
  }];
  let parameters = (ins
    OptionalParameter<"StringAttr">:$type,
    OptionalParameter<"std::optional<int64_t>">:$degree,
    OptionalParameter<"std::optional<int64_t>">:$interval,
    OptionalParameter<"std::optional<int64_t>">:$logIntervalReduction,
    OptionalParameter<"std::optional<int64_t>">:$invDegree,
    OptionalParameter<"StringAttr">:$invType,
    OptionalParameter<"FloatAttr">:$invInterval
  );
  let genVerifyDecl = 1;
}

def Cheddar_BootstrapConfigAttr
    : Cheddar_Attribute<"BootstrapConfig", "bootstrap_config"> {
  let summary = "How the bootstrap circuit splits the levels above the chain";
  let description = [{
    The inputs of Cyclops' `BootParameter`: the CoeffToSlot and SlotToCoeff
    level budgets (a depth/rotation trade-off, cf. OpenFHE's
    level-budget-encode/decode), the number of EvalMod levels the chosen
    approximation consumes, the message headroom `logMessageRatio`
    (~ log2(q0 / scale); Cyclops' default when omitted) and the approximation
    itself (`evalMod`; Cyclops' default when omitted).

    The bootstrap starts at the top of the modulus chain and lands
    `numCtsLevels + numEvalModLevels + numStcLevels` levels lower, at the
    chain's default encryption level.
  }];
  let parameters = (ins
    "int64_t":$numCtsLevels,
    "int64_t":$numStcLevels,
    "int64_t":$numEvalModLevels,
    OptionalParameter<"std::optional<int64_t>">:$logMessageRatio,
    OptionalParameter<"EvalModAttr">:$evalMod
  );
  let genVerifyDecl = 1;
}

def Cheddar_ParameterSetAttr
    : Cheddar_Attribute<"ParameterSet", "parameter_set", [
        AttrParamPositive<"logN">,
        AttrParamPositive<"logScale">,
        AttrParamNonEmptyArray<"mainPrimes">,
        AttrParamNonEmptyArray<"auxPrimes">,
        OptionalAttrParamArrayCount<"additionalBase", 2>,
        OptionalAttrParamOneOf<"wordBits", [32, 64]>,
        OptionalAttrParamRequiredWhen<"numCtsLevels", "boot">,
        OptionalAttrParamRequiredWhen<"numStcLevels", "boot">,
      ]> {
  let summary = "CHEDDAR runtime parameter set";
  let description = [{
    Everything the runtime's `Parameter<word>` is built from, in the runtime's
    own terms: the ring (`logN`), the base scale (`logScale`), the prime pools
    (`mainPrimes`, `terminalPrimes`, `auxPrimes`) and the modulus chain as a
    `levelConfig` of `(numMain, numTerminal)` pairs, one per level from level 0
    up, each naming how many main and terminal primes that level is built from.
    Consecutive levels need not be prefixes of each other; a 32-bit word chain
    spends two or three primes per level and moves terminal primes in and out.

    Everything but the ring, the scale and the main/aux pools is optional and
    defaults to what HEIR's generated 64-bit chains use: one main prime per
    level (`levelConfig = (1,0), (2,0), ...`), no terminal primes, 64-bit words,
    fresh encryption at the top level, and the runtime's own defaults for the
    key-switching policy (`defaultNumAux`, `levelSpecificKs`, `maxKeySwitchAux`,
    `maxLogPq`) and the secret-key hamming weights.

    `defaultEncryptionLevel` is the level fresh ciphertexts and bootstrap
    outputs sit at; the levels above it (if any) belong to the bootstrap
    circuit.

    `boot`, `numCtsLevels` and `numStcLevels` record the bootstrapping level
    budgets a parameter file loaded by generate-param-ckks carries. The
    key-switching policy fields are only understood by the Cyclops runtime.
  }];
  let parameters = (ins
    AttrParameter<"int", "Log2 of the polynomial ring degree.">:$logN,
    AttrParameter<"int", "Log2 of the base scaling factor at level 0.">:$logScale,
    AttrParameter<"DenseI64ArrayAttr", "Array of main RNS primes.">:$mainPrimes,
    AttrParameter<"DenseI64ArrayAttr", "Array of auxiliary (special) RNS primes for key switching.">:$auxPrimes,
    OptionalParameter<"DenseI64ArrayAttr", "Optional array of terminal RNS primes.">:$terminalPrimes,
    OptionalParameter<"DenseI32ArrayAttr",
      "Optional flattened array of `[numMain_0, numTerminal_0, numMain_1, "
      "numTerminal_1, ...]` pairs for each level from level 0 up to maxLevel.">:$levelConfig,
    OptionalParameter<"std::optional<int>",
      "Optional word bit width (32 or 64, defaults to 32 if all primes < 2^31 else 64).">:$wordBits,
    OptionalParameter<"std::optional<int>",
      "Optional default encryption level. Must be a valid level index into "
      "`levelConfig` when both are present; levels above it are reserved for "
      "bootstrapping.">:$defaultEncryptionLevel,
    OptionalParameter<"DenseI32ArrayAttr",
      "Optional 2-element array `[numMain, numTerminal]` for additional base "
      "primes at level 0.">:$additionalBase,
    OptionalParameter<"std::optional<int64_t>",
      "Optional number of auxiliary primes key switching uses by default "
      "(Cyclops).">:$defaultNumAux,
    OptionalParameter<"BoolAttr",
      "Optional switch for level-specific key switching (Cyclops).">:$levelSpecificKs,
    OptionalParameter<"std::optional<int64_t>",
      "Optional cap on the auxiliary primes of a key switch (Cyclops).">:$maxKeySwitchAux,
    OptionalParameter<"FloatAttr",
      "Optional key-switching modulus budget in bits (Cyclops).">:$maxLogPq,
    OptionalParameter<"std::optional<int>", "Optional dense secret key Hamming weight.">:$denseHammingWeight,
    OptionalParameter<"std::optional<int>", "Optional sparse secret key Hamming weight.">:$sparseHammingWeight,
    DefaultValuedParameter<"bool", "false",
      "Whether bootstrapping is enabled (defaults to false). When true, a "
      "`cheddar::BootContext` must be constructed and `numCtsLevels` and "
      "`numStcLevels` are required.">:$boot,
    OptionalParameter<"std::optional<int>", "Optional CoeffToSlot level budget for bootstrapping.">:$numCtsLevels,
    OptionalParameter<"std::optional<int>", "Optional SlotToCoeff level budget for bootstrapping.">:$numStcLevels
  );
  // A parameter set without a key-switching policy.
  let builders = [
    AttrBuilder<(ins "int":$logN, "int":$logScale,
                     "DenseI64ArrayAttr":$mainPrimes,
                     "DenseI64ArrayAttr":$auxPrimes,
                     "DenseI64ArrayAttr":$terminalPrimes,
                     "DenseI32ArrayAttr":$levelConfig,
                     "std::optional<int>":$wordBits,
                     "std::optional<int>":$defaultEncryptionLevel,
                     "DenseI32ArrayAttr":$additionalBase,
                     "std::optional<int>":$denseHammingWeight,
                     "std::optional<int>":$sparseHammingWeight,
                     "bool":$boot,
                     "std::optional<int>":$numCtsLevels,
                     "std::optional<int>":$numStcLevels), [{
      return $_get($_ctxt, logN, logScale, mainPrimes, auxPrimes,
                   terminalPrimes, levelConfig, wordBits,
                   defaultEncryptionLevel, additionalBase,
                   std::optional<int64_t>(), BoolAttr(),
                   std::optional<int64_t>(), FloatAttr(), denseHammingWeight,
                   sparseHammingWeight, boot, numCtsLevels, numStcLevels);
    }]>
  ];
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    // The word width the primes are meant for (64 unless stated).
    int64_t getWordBitsOrDefault() const;
    // The (numMain, numTerminal) pair of every level, level 0 first; one main
    // prime per level unless a levelConfig is given.
    ::llvm::SmallVector<std::pair<int64_t, int64_t>> getLevelPairs() const;
    int64_t getMaxLevel() const;
    // The level fresh ciphertexts sit at: the top level unless stated.
    int64_t getDefaultEncryptionLevelOrDefault() const;
    std::pair<int64_t, int64_t> getAdditionalBasePair() const;
  }];
}

#endif  // LIB_DIALECT_CHEDDAR_IR_CHEDDARATTRIBUTES_TD_
