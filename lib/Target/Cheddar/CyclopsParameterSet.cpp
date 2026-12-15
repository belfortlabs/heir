#include "lib/Target/Cheddar/CyclopsParameterSet.h"

#include <string>

#include "lib/Target/Cheddar/CyclopsPlanner.h"
#include "llvm/include/llvm/ADT/StringRef.h"  // from @llvm-project
#include "llvm/include/llvm/ADT/Twine.h"      // from @llvm-project
#include "llvm/include/llvm/Support/Error.h"  // from @llvm-project

namespace mlir {
namespace heir {
namespace cheddar {

llvm::Expected<std::string> expandCyclopsParameterSet(
    llvm::StringRef parameterSet, llvm::StringRef profile) {
  const CyclopsPlanner& api = getCyclopsPlanner();
  if (!api.bootstrapFamilyError.empty())
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        "reading a Cyclops bootstrap-family parameter file needs "
        "libcyclops_planner with the bootstrap-family functions: " +
            api.bootstrapFamilyError);
  // The planner reads NUL-terminated strings.
  std::string text = parameterSet.str();
  std::string name = profile.str();
  char* expanded = nullptr;
  char* error = nullptr;
  if (api.cyclops_expand_parameter_set(text.c_str(), name.c_str(), &expanded,
                                       &error) != 0) {
    std::string message = error ? error : "out of memory";
    api.cyclops_free_error(error);
    return llvm::createStringError(
        llvm::inconvertibleErrorCode(),
        llvm::Twine("cannot expand the bootstrap family for profile ") + name +
            ": " + message);
  }
  std::string result = expanded;
  api.cyclops_free_error(expanded);
  return result;
}

}  // namespace cheddar
}  // namespace heir
}  // namespace mlir
