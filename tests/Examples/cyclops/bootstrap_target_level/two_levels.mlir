// Two inputs, each dropped to level 0 and bootstrapped, one to level 4 and one
// to level 9 of the 14lvl profile of param_35.json, and returned as they come
// out of the bootstrap. See README.md.
!ty = tensor<32768xf32>
func.func @two_levels(%x: !ty {secret.secret}, %y: !ty {secret.secret}) -> (!ty, !ty) {
  %x0 = mgmt.level_reduce %x {levelToDrop = 14 : i64} : !ty
  %xb = mgmt.bootstrap %x0 : !ty
  %x4 = mgmt.level_reduce %xb {levelToDrop = 10 : i64} : !ty
  %y0 = mgmt.level_reduce %y {levelToDrop = 14 : i64} : !ty
  %yb = mgmt.bootstrap %y0 : !ty
  %y9 = mgmt.level_reduce %yb {levelToDrop = 5 : i64} : !ty
  return %x4, %y9 : !ty, !ty
}
