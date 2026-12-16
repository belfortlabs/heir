# Cyclops parameter files used as fixtures by the tests of the Cyclops
# parameter-file import. The two bootparam files (the JSON primegen32.py
# writes) are copied unchanged from client/parameters/ of belfortlabs/cyclops at
# c4b4d20487ff855811f3d8de0592ab6871d70ff3. Later Cyclops commits ship
# bootstrap-family files instead, which cyclops_expand_parameter_set expands
# into this multi-profile format; param_35.json is one, copied unchanged from
# client/parameters/ at 6caea7b8.

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

filegroup(
    name = "parameter_files",
    srcs = [
        "bootparam_35bit_14lvl.json",
        "bootparam_35bit_19lvl.json",
        "param_35.json",
    ],
)
