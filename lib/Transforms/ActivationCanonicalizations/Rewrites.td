#ifndef LIB_TRANSFORMS_ACTIVATIONCANONICALIZATIONS_REWRITES_TD_
#define LIB_TRANSFORMS_ACTIVATIONCANONICALIZATIONS_REWRITES_TD_

include "mlir/Dialect/Arith/IR/ArithOps.td"
include "mlir/Dialect/Tensor/IR/TensorOps.td"
include "mlir/Dialect/Math/IR/MathOps.td"
include "mlir/IR/PatternBase.td"
include "lib/Dialect/MathExt/IR/MathExtOps.td"

// select(a >= c, a, c) = max(a, c) for floats is handled by the C++
// `SelectGreaterThanEqualFloatPattern` in ActivationCanonicalizations.cpp.

// select(a >= c, a, c) = max(a, c)
def SelectGreaterThanEqualUnsigned : Pat<
  (SelectOp
    (Arith_CmpIOp $pred, $a, $c), $a, $c),
  (Arith_MaxUIOp $a, $c),
  [(Constraint<
            CPred<"$0.getValue() == arith::CmpIPredicate::ugt || "
                  "$0.getValue() == arith::CmpIPredicate::uge">> $pred)]>;

// select(a >= c, a, c) = max(a, c)
def SelectGreaterThanEqualSigned : Pat<
  (SelectOp
    (Arith_CmpIOp $pred, $a, $c), $a, $c),
  (Arith_MaxSIOp $a, $c),
  [(Constraint<
            CPred<"$0.getValue() == arith::CmpIPredicate::sgt || "
                  "$0.getValue() == arith::CmpIPredicate::sge">> $pred)]>;

// 1 / (1 + exp(-x)) = math_ext.sigmoid(x) is handled by the C++ `SigmoidPattern`
// in ActivationCanonicalizations.cpp.

#endif // LIB_TRANSFORMS_ACTIVATIONCANONICALIZATIONS_REWRITES_TD_
