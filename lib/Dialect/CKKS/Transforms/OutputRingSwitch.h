#ifndef LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRINGSWITCH_H_
#define LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRINGSWITCH_H_

#include <cstdint>

#include "mlir/include/mlir/Analysis/Presburger/IntegerRelation.h"  // from @llvm-project

// IWYU pragma: begin_keep
#include "lib/Dialect/CKKS/IR/CKKSDialect.h"
#include "mlir/include/mlir/Pass/Pass.h"  // from @llvm-project
// IWYU pragma: end_keep

namespace mlir {
namespace heir {
namespace ckks {

#define GEN_PASS_DECL_OUTPUTRINGSWITCH
#include "lib/Dialect/CKKS/Transforms/Passes.h.inc"

// Whether a layout relation `data -> [ct, slot]` assigns slot s and slot
// s + period of the same ciphertext the same data, for every s with
// s + period < numSlots. Slots the relation leaves empty only need to be empty
// at both ends as well.
bool isLayoutPeriodic(const presburger::IntegerRelation& relation,
                      int64_t period, int64_t numSlots);

}  // namespace ckks
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_CKKS_TRANSFORMS_OUTPUTRINGSWITCH_H_
