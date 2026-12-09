#include "lib/Parameters/Cheddar/DefaultCyclopsParameters.h"

#include "llvm/include/llvm/ADT/StringRef.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

namespace {
// A raw string literal holding data/bootparam_35bit_14lvl.json.
constexpr char kDefaultCyclopsParameterFile[] =
#include "lib/Parameters/Cheddar/DefaultCyclopsParameters.inc"
    ;
}  // namespace

llvm::StringRef defaultCyclopsParameterFile() {
  return kDefaultCyclopsParameterFile;
}

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir
