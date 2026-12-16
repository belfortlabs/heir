#ifndef LIB_DIALECT_CHEDDAR_IR_CHEDDARATTRIBUTES_H_
#define LIB_DIALECT_CHEDDAR_IR_CHEDDARATTRIBUTES_H_

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

// IWYU pragma: begin_keep
#include "lib/Dialect/Cheddar/IR/CheddarDialect.h"
#include "llvm/include/llvm/ADT/SmallVector.h"       // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinAttributes.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_ATTRDEF_CLASSES
#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h.inc"

namespace mlir {
namespace heir {
namespace cheddar {

// Module attributes generate-param-ckks records when the modulus chain comes
// from a Cyclops parameter file rather than from HEIR's own prime generation:
// the runtime parameter set and, for programs that bootstrap, the bootstrap
// split. cheddar-configure-crypto-context consumes both.
constexpr ::llvm::StringLiteral kParameterSetAttrName = "cheddar.parameter_set";
constexpr ::llvm::StringLiteral kBootstrapConfigAttrName =
    "cheddar.bootstrap_config";
// Module attribute generate-param-ckks records when the parameter file is a
// Cyclops bootstrap family and the program bootstraps (see
// ParameterFamilyAttr). cheddar-fold-bootstrap-target-level reads it, and
// cheddar-configure-crypto-context moves it onto cheddar.make_parameter.
constexpr ::llvm::StringLiteral kParameterFamilyAttrName =
    "cheddar.parameter_family";

// The name of Cyclops' built-in C2S-first bootstrap profile that lands at
// `level`.
inline std::string bootstrapProfileName(int64_t level) {
  return std::to_string(level) + "lvl";
}

// Cyclops' BootParameter::kDefaultLogMessageRatio: the message ratio of a
// bootstrap whose config gives none, which is also the ratio Cyclops builds a
// profile's bootstrap with when the profile states none.
constexpr int64_t kCyclopsDefaultLogMessageRatio = 5;

// Module attribute naming the word width of the generated C++ (32 or 64),
// recorded by cheddar-configure-crypto-context for the EmitC entry interface.
constexpr ::llvm::StringLiteral kWordBitsAttrName = "cheddar.word_bits";

// Unit module attribute cheddar-configure-crypto-context records when the
// generated Parameter is loaded from a Cyclops bootstrap family, so that the
// EmitC entry interface includes Cyclops' parameter loader.
constexpr ::llvm::StringLiteral kUsesParameterLoaderAttrName =
    "cheddar.uses_parameter_loader";

// The EvalMod approximation names a parameter file may use.
constexpr ::llvm::StringLiteral kEvalModTypes[] = {
    "cos_hk", "cos_hk_even", "cos_cheby", "sin_cheby", "exp_complex"};
constexpr ::llvm::StringLiteral kEvalModInvTypes[] = {"taylor", "cheby"};

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_CHEDDAR_IR_CHEDDARATTRIBUTES_H_
