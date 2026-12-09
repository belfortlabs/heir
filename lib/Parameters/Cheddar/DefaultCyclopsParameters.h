#ifndef LIB_PARAMETERS_CHEDDAR_DEFAULTCYCLOPSPARAMETERS_H_
#define LIB_PARAMETERS_CHEDDAR_DEFAULTCYCLOPSPARAMETERS_H_

#include "llvm/include/llvm/ADT/StringRef.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

// The JSON text of the Cyclops parameter set a Cheddar backend module is
// compiled for when no parameter file is named: 32-bit words, a 35-bit scale,
// 14 levels below the bootstrap, and ring degrees 2^13 to 2^16
// (data/bootparam_35bit_14lvl.json, written by Cyclops' primegen32.py).
llvm::StringRef defaultCyclopsParameterFile();

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir

#endif  // LIB_PARAMETERS_CHEDDAR_DEFAULTCYCLOPSPARAMETERS_H_
