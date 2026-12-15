// RUN: heir-opt %s --cheddar-plan-evaluation-keys --verify-diagnostics
// REQUIRES: cyclops-planner

// The keys of a bootstrap landing below its profile's output level are planned
// for the bootstrap the client setup describes; without it there is none.
// expected-error@+1 {{bootstraps to lower levels require the bootstrap planning attributes}}
func.func @setup() attributes {cheddar.rotation_keys = array<i64: 3, 1>, heir.interface = {roles = ["client.setup"]}} {
  %p = cheddar.make_parameter {family = #cheddar.parameter_family<definition = "{}", profile = "2lvl", outputLevels = [0]>, parameterSet = #cheddar.parameter_set<logN = 12, logScale = 28, mainPrimes = [2013265921, 1811939329, 2113929217, 1711276033], auxPrimes = [469762049, 754974721], terminalPrimes = [167772161, 998244353], levelConfig = [0, 2, 2, 1, 4, 0], wordBits = 32>} : !cheddar.parameter
  return
}
