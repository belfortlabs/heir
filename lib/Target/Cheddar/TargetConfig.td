include "lib/Target/CompilationTarget/HEIRTarget.td"

def Cheddar : CompilationTarget<"cheddar"> {
  // scale-snu/cheddar's bootstrap circuit uses a separate extension of the
  // compute modulus chain, so a bootstrap consumes no compute levels.
  let bootstrapLevelsConsumed = 0;

  let hasKernelLinearTransform = 1;
  let supportsSingleDiagonalPreparedLinearTransform = 0;
  let hasKernelChebyshev = 1;

  // Cheddar rejects ciphertext-plaintext operations with different prime sets.
  let requiresMatchingCiphertextPlaintextLevels = 1;

  // scale-snu/cheddar exposes one canonical scale per level and has no
  // operation for a same-level scalar scale correction.
  let supportsAdjustScale = 0;
}
