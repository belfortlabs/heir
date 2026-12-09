// RUN: not heir-opt --cheddar-configure-crypto-context="entry-function=main use-cyclops-runtime=true" %s 2>&1 | FileCheck %s

// The Cyclops runtime is only targeted with 32-bit words. A module whose
// chain was generated with one 64-bit-word prime per level is rejected.

// CHECK: the Cyclops runtime requires a parameter set of 32-bit words, but this one has 64-bit words
module attributes {backend.cheddar, scheme.ckks, ckks.schemeParam = #ckks.scheme_param<logN = 13, Q = [36028797019389953, 35184372121601], P = [1152921504606994433], logDefaultScale = 45>} {
  func.func @main(%ctx: !cheddar.context, %ct: !cheddar.ciphertext) -> !cheddar.ciphertext {
    return %ct : !cheddar.ciphertext
  }
}
