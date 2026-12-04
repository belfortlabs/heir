// RUN: heir-opt '--cheddar-configure-crypto-context=entry-function=main use-cyclops-runtime=true' --verify-diagnostics %s

!boot_context = !cheddar.boot_context
!ciphertext = !cheddar.ciphertext
!evk_map = !cheddar.evk_map

// A first modulus just below 2^60 and a first P prime just above it exceed the
// 120 bits Cyclops allows for the dense-to-sparse bootstrapping key.
module attributes {
  cheddar.boot.num_cts = 4 : i64,
  cheddar.boot.num_stc = 3 : i64,
  ckks.schemeParam = #ckks.scheme_param<logN = 16, Q = [1152921504606584833, 1099515691009, 1099523555329, 1099525128193, 1099526176769, 1099529060353, 1099535220737, 1099536138241, 1099537580033, 1099538104321, 1099540725761, 1099540856833, 1099543085057, 36028797019488257, 36028797023420417, 36028797024206849, 36028797025124353, 36028797032202241, 36028797033644033, 36028797037576193, 36028797048324097, 36028797048586241, 36028797049896961, 36028797051863041, 36028797053698049, 36028797054222337], P = [1152921504614055937, 72057594040680449, 72057594042646529, 72057594047889409, 72057594057195521, 72057594058375169, 72057594058899457], logDefaultScale = 40>,
  scheme.actual_slot_count = 32768 : i64,
  scheme.requested_slot_count = 8 : i64
} {
  // expected-error@+1 {{the first Q prime 1152921504606584833 and the first P prime 1152921504614055937 have a product above 2^120}}
  func.func @main(%ctx: !boot_context, %ct: tensor<!ciphertext>, %evk: !evk_map) -> tensor<!ciphertext> {
    %dest = bufferization.alloc_tensor() : tensor<!ciphertext>
    %result = cheddar.boot %ctx, %ct, %evk, %dest : (!boot_context, tensor<!ciphertext>, !evk_map, tensor<!ciphertext>) -> tensor<!ciphertext>
    return %result : tensor<!ciphertext>
  }
}
