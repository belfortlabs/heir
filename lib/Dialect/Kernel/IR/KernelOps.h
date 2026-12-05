#ifndef LIB_DIALECT_KERNEL_IR_KERNELOPS_H_
#define LIB_DIALECT_KERNEL_IR_KERNELOPS_H_

// IWYU pragma: begin_keep
#include "lib/Dialect/HEIRInterfaces.h"
#include "lib/Dialect/Kernel/IR/KernelDialect.h"
#include "lib/Dialect/Kernel/IR/KernelTypes.h"
#include "mlir/include/mlir/IR/BuiltinOps.h"    // from @llvm-project
#include "mlir/include/mlir/IR/BuiltinTypes.h"  // from @llvm-project
#include "mlir/include/mlir/IR/Dialect.h"       // from @llvm-project
#include "mlir/include/mlir/IR/OpDefinition.h"  // from @llvm-project
#include "mlir/include/mlir/Interfaces/InferTypeOpInterface.h"  // from @llvm-project
// IWYU pragma: end_keep

#define GET_OP_CLASSES
#include "lib/Dialect/Kernel/IR/KernelOps.h.inc"

namespace mlir {
namespace heir {
namespace kernel {

// The magnitude below which a trailing Chebyshev coefficient does not count
// towards the degree of a series that a Cheddar runtime evaluates. This is
// scale-snu CHEDDAR's kZeroCoeffThreshold: its EvalPoly drops such
// coefficients before it derives its level consumption from the degree.
inline constexpr double kCheddarZeroCoefficientThreshold = 1e-9;

// The degree of the Chebyshev series `coefficients` on a Cheddar runtime: the
// index of the last coefficient whose magnitude reaches
// kCheddarZeroCoefficientThreshold, or zero if there is none. Level analysis
// uses this degree, so a lowering must hand the runtime exactly the
// coefficients up to it: the Cyclops runtime drops only trailing coefficients
// that are exactly zero, and given the full list it would evaluate a series of
// a higher degree than the one the levels were assigned for.
unsigned cheddarChebyshevDegree(ArrayAttr coefficients);

}  // namespace kernel
}  // namespace heir
}  // namespace mlir

#endif  // LIB_DIALECT_KERNEL_IR_KERNELOPS_H_
