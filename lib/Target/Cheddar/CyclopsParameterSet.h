#ifndef LIB_TARGET_CHEDDAR_CYCLOPSPARAMETERSET_H_
#define LIB_TARGET_CHEDDAR_CYCLOPSPARAMETERSET_H_

#include <string>

#include "llvm/include/llvm/ADT/StringRef.h"  // from @llvm-project
#include "llvm/include/llvm/Support/Error.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

// Expands `parameterSet`, the text of a Cyclops `cyclops.bootstrap-family`
// parameter file, into the text of the `cyclops.multi_profile_parameter_set`
// it describes for the built-in bootstrap profile `profile` (e.g. "14lvl"), as
// Cyclops' parameter loader does: the chain ends at the profile's output level
// and its bootstrap schedule follows. "normal" is the chain without a
// bootstrap. Fails when the planner library lacks the bootstrap-family
// functions, the profile is unknown, or the family cannot hold it.
llvm::Expected<std::string> expandCyclopsParameterSet(
    llvm::StringRef parameterSet, llvm::StringRef profile);

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir

#endif  // LIB_TARGET_CHEDDAR_CYCLOPSPARAMETERSET_H_
