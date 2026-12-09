# Cyclops parameter files (the JSON primegen32.py writes) used as fixtures by
# the tests of the Cyclops parameter-file import: the built-in chain of
# lib/Parameters/Cheddar and a deeper one. Both are copied unchanged from
# client/parameters/ of belfortlabs/cyclops at
# c4b4d20487ff855811f3d8de0592ab6871d70ff3. Later Cyclops commits ship
# bootstrap-family files instead, which cyclops_expand_parameter_set expands
# into this multi-profile format.

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

filegroup(
    name = "parameter_files",
    srcs = [
        "bootparam_35bit_19lvl.json",
        "@heir//lib/Parameters/Cheddar:data/bootparam_35bit_14lvl.json",
    ],
)
