#ifndef LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRESULTS_H_
#define LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRESULTS_H_

#include <cstdint>

#include "lib/Dialect/Cheddar/IR/CheddarAttributes.h"
#include "lib/Dialect/LWE/IR/LWETypes.h"
#include "llvm/include/llvm/ADT/STLFunctionalExtras.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/SmallVector.h"          // from @llvm-project
#include "llvm/include/llvm/ADT/StringRef.h"            // from @llvm-project
#include "mlir/include/mlir/Dialect/Func/IR/FuncOps.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Builders.h"              // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinOps.h"            // from @llvm-project
#include "mlir/include/mlir/IR/Location.h"              // from @llvm-project
#include "mlir/include/mlir/IR/Types.h"                 // from @llvm-project
#include "mlir/include/mlir/IR/Value.h"                 // from @llvm-project

// Helpers for the passes that change the ciphertexts an entry function returns
// to the client: ckks-output-ring-switch and ckks-output-level-reduce.

namespace mlir {
namespace heir {
namespace ckks {

// The bits generate-param-ckks leaves between the scaled magnitude of a
// level-0 value and the level-0 modulus.
inline constexpr double kLevelZeroMarginBits = 2;

// The logical names of the entries that have client.decrypt helpers. A
// logical name need not be a symbol name.
SmallVector<StringRef> entriesWithDecryptHelpers(ModuleOp module);

// The Cyclops parameters the emitted client constructs: the imported
// cheddar.parameter_set, or the one configure-crypto-context derives from
// ckks.schemeParam. Null when the module has neither. The fields
// configure-crypto-context adds (encryption level, hamming weights) change
// neither the level moduli nor the ring-switch key.
cheddar::ParameterSetAttr parameterSetOf(ModuleOp module);

// The lowest level to which result `index` of `entry`, of ciphertext type
// `ctType`, can be reduced. The Cyclops runtime lowers ckks.level_reduce to
// LevelDownAndAdjustScale, which moves the scale from the canonical scale of
// the source level to the canonical scale of the target level. The scaled
// cleartext must stay within the modulus of the lower level: the log2 range
// generate-param-ckks recorded on the result, plus the scale at the target
// level and kLevelZeroMarginBits, must not exceed log2 of that level's
// modulus. The moduli and the canonical scales come from the primes and the
// level layout of `parameterSet`, not from the model chain of
// ckks.scheme_param, which rounds each level of a parameter file to whole
// bits. Without a recorded range, the result's own level.
int64_t lowestFittingLevel(func::FuncOp entry, int64_t index,
                           lwe::LWECiphertextType ctType,
                           cheddar::ParameterSetAttr parameterSet);

// `ciphertext` reduced to `level` with ckks.level_reduce, or `ciphertext`
// itself when it is not above that level.
Value reduceToLevel(OpBuilder& builder, Location loc, Value ciphertext,
                    int64_t level);

// `transform` applied to a ciphertext, or to each element of a static tensor
// of them. The passes run after the ops were scalarized, so they scalarize the
// ops they add.
Value mapCiphertexts(
    OpBuilder& builder, Location loc, Value value,
    function_ref<Value(OpBuilder&, Location, Value)> transform);

// Whether result `index` of `func` reaches the client only through
// `contract`: every call to `func` returns the result, and so on up to
// `contract`, which nothing calls. retypeResult then retypes the result
// along that chain alone. A caller that uses the result otherwise, such as a
// debug call, still expects the original type, and another entry that
// returns it would leave with the new type but its own record and decrypt
// helper unchanged.
bool onlyReturned(ModuleOp module, func::FuncOp func, unsigned index,
                  func::FuncOp contract);

// Sets result `index` of `func` to `type`, and so the results of the calls to
// it and of the functions that return those results.
void retypeResult(ModuleOp module, func::FuncOp func, unsigned index,
                  Type type);

}  // namespace ckks
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRESULTS_H_
