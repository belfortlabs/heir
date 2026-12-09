#ifndef LIB_ANALYSIS_RANGEANALYSIS_RANGEANALYSIS_H_
#define LIB_ANALYSIS_RANGEANALYSIS_RANGEANALYSIS_H_

#include <algorithm>
#include <cassert>
#include <optional>

#include "lib/Utils/LogArithmetic.h"
#include "lib/Utils/Utils.h"
#include "llvm/include/llvm/Support/raw_ostream.h"  // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlow/SparseAnalysis.h"  // from @llvm-project
#include "mlir/include/mlir/Analysis/DataFlowFramework.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Operation.h"                // from @llvm-project
#include "mlir/include/mlir/Interfaces/CallInterfaces.h"   // from @llvm-project
#include "mlir/include/mlir/Support/LLVM.h"                // from @llvm-project

namespace mlir {
namespace heir {

class RangeState {
 public:
  /// Represents a range using Log2Arithmetic.
  /// Here we only store the bound.
  /// For [a, b], store Log2Arithmetic::of(max(abs(a), abs(b))).
  using RangeType = Log2Arithmetic;

  RangeState() : range(std::nullopt) {}
  explicit RangeState(RangeType range) : range(range) {}
  ~RangeState() = default;

  /// The state of a value that no bound is known for, such as one a loop
  /// keeps adding to.
  static RangeState getUnbounded() {
    RangeState state;
    state.unbounded = true;
    return state;
  }

  RangeType getRange() const {
    assert(isInitialized() && !isUnbounded());
    return range.value();
  }
  RangeType get() const { return getRange(); }

  bool operator==(const RangeState& rhs) const {
    return unbounded == rhs.unbounded && range == rhs.range;
  }

  bool isInitialized() const { return unbounded || range.has_value(); }
  bool isUnbounded() const { return unbounded; }

  static RangeState join(const RangeState& lhs, const RangeState& rhs) {
    if (lhs.isUnbounded() || rhs.isUnbounded()) return getUnbounded();
    if (!lhs.isInitialized()) return rhs;
    if (!rhs.isInitialized()) return lhs;

    return RangeState{std::max(lhs.getRange(), rhs.getRange())};
  }

  void print(llvm::raw_ostream& os) const {
    if (isUnbounded()) {
      os << "RangeState(unbounded)";
    } else if (isInitialized()) {
      os << "RangeState(normal: "
         << doubleToString2Prec(range.value().getValue())
         << ", log2: " << doubleToString2Prec(range.value().getLog2Value())
         << ")";
    } else {
      os << "RangeState(uninitialized)";
    }
  }

  friend llvm::raw_ostream& operator<<(llvm::raw_ostream& os,
                                       const RangeState& state) {
    state.print(os);
    return os;
  }

 private:
  std::optional<RangeType> range;
  bool unbounded = false;
};

class RangeLattice : public dataflow::Lattice<RangeState> {
 public:
  using Lattice::Lattice;

  ChangeResult join(const AbstractSparseLattice& rhs) override {
    return join(static_cast<const RangeLattice&>(rhs).getValue());
  }

  /// Joins `rhs` into the value. A bound can grow without end, for example
  /// that of a tensor a loop accumulates into, so a value whose bound has
  /// grown kMaxIncreases times is widened to unbounded.
  ChangeResult join(const RangeState& rhs) {
    bool hadBound = getValue().isInitialized();
    ChangeResult result = Lattice::join(rhs);
    if (result == ChangeResult::Change && hadBound &&
        ++numIncreases > kMaxIncreases) {
      getValue() = RangeState::getUnbounded();
    }
    return result;
  }

 private:
  static constexpr int kMaxIncreases = 32;
  int numIncreases = 0;
};

class RangeAnalysis
    : public dataflow::SparseForwardDataFlowAnalysis<RangeLattice> {
 public:
  using SparseForwardDataFlowAnalysis::SparseForwardDataFlowAnalysis;

  RangeAnalysis(DataFlowSolver& solver, Log2Arithmetic inputRange)
      : dataflow::SparseForwardDataFlowAnalysis<RangeLattice>(solver),
        inputRange(inputRange) {}

  void setToEntryState(RangeLattice* lattice) override {
    // This handles both secret input and plaintext func arg
    propagateIfChanged(lattice, lattice->join(RangeState({inputRange})));
  }

  LogicalResult visitOperation(Operation* op,
                               ArrayRef<const RangeLattice*> operands,
                               ArrayRef<RangeLattice*> results) override;

  void visitExternalCall(CallOpInterface call,
                         ArrayRef<const RangeLattice*> argumentLattices,
                         ArrayRef<RangeLattice*> resultLattices) override;

 private:
  Log2Arithmetic inputRange;
};

std::optional<RangeState::RangeType> getRange(Value value,
                                              DataFlowSolver* solver);

}  // namespace heir
}  // namespace mlir

#endif  // LIB_ANALYSIS_RANGEANALYSIS_RANGEANALYSIS_H_
