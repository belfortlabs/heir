// RUN: not heir-opt --generate-param-ckks="cheddar-parameter-file=%S/../../Parameters/cyclops/param_35.json min-slot-count=8" %s 2>&1 | FileCheck %s --check-prefix=NO-PROFILE
// RUN: not heir-opt --generate-param-ckks="cheddar-parameter-file=%S/../../Parameters/cyclops/param_35.json cheddar-bootstrap-profile=14lvl_s2c min-slot-count=8" %s 2>&1 | FileCheck %s --check-prefix=S2C
// RUN: not heir-opt --generate-param-ckks="cheddar-parameter-file=%S/../../Parameters/cyclops/param_35.json cheddar-bootstrap-profile=nolvl min-slot-count=8" %s 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// RUN: not heir-opt --generate-param-ckks="cheddar-parameter-file=%S/../../Parameters/cyclops/bootparam_35bit_14lvl.json cheddar-bootstrap-profile=14lvl min-slot-count=8" %s 2>&1 | FileCheck %s --check-prefix=NOT-FAMILY
// REQUIRES: cyclops-planner

// A family has no bootstrap schedule of its own, so a bootstrapping program
// names the profile; HEIR emits the C2S-first circuit only; the profile must
// be one of Cyclops' built-in ones; and a file with a fixed schedule takes no
// profile.

// NO-PROFILE: param_35.json is a Cyclops bootstrap family; a bootstrapping program names its bootstrap profile with cheddar-bootstrap-profile
// S2C: ring_chain boot circuit must be c2s_first
// UNKNOWN: cannot expand the bootstrap family for profile nolvl
// NOT-FAMILY: cheddar-bootstrap-profile needs a Cyclops bootstrap-family parameter file
module attributes {backend.cheddar, scheme.ckks} {
  func.func @bootstrap(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 12>}) -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 11>}) {
    %0 = secret.generic(%arg0: !secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 12>}) attrs = {arg0 = {mgmt.mgmt = #mgmt.mgmt<level = 12>}} {
    ^body(%input: f32):
      %1 = mgmt.bootstrap %input {mgmt.mgmt = #mgmt.mgmt<level = 12>} : f32
      %2 = mgmt.modreduce %1 {mgmt.mgmt = #mgmt.mgmt<level = 11>} : f32
      secret.yield %2 : f32
    } -> (!secret.secret<f32> {mgmt.mgmt = #mgmt.mgmt<level = 11>})
    return %0 : !secret.secret<f32>
  }
}
