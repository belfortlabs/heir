# Cheddar parameter loading module

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_applicable_licenses = ["@heir//:license"],
    default_visibility = ["//visibility:public"],
)

cc_library(
    name = "ParameterFile",
    srcs = ["ParameterFile.cpp"],
    hdrs = ["ParameterFile.h"],
    deps = [
        "@heir//lib/Dialect/CKKS/IR:Dialect",
        "@heir//lib/Dialect/CKKS/IR:Enums",
        "@heir//lib/Dialect/Cheddar/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

cc_test(
    name = "ParameterFileTest",
    srcs = ["ParameterFileTest.cpp"],
    data = ["@cheddar//parameters:param_files"],
    deps = [
        ":ParameterFile",
        "@bazel_tools//tools/cpp/runfiles",
        "@googletest//:gtest_main",
        "@heir//lib/Dialect/CKKS/IR:Dialect",
        "@heir//lib/Dialect/CKKS/IR:Enums",
        "@heir//lib/Dialect/Cheddar/IR:Dialect",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
)

# The modulus-chain model of CHEDDAR and Cyclops parameter files (level
# layouts, ring profiles, bootstrap split).
cc_library(
    name = "ChainParameterFile",
    srcs = ["ChainParameterFile.cpp"],
    hdrs = ["ChainParameterFile.h"],
    deps = [
        "@llvm-project//llvm:Support",
    ],
)

cc_test(
    name = "ChainParameterFileTest",
    srcs = ["ChainParameterFileTest.cpp"],
    deps = [
        ":ChainParameterFile",
        "@googletest//:gtest_main",
        "@llvm-project//llvm:Support",
    ],
)

# The Cyclops parameter set a Cheddar backend module is compiled for unless a
# parameter file is named. It is copied unchanged from client/parameters/ of
# belfortlabs/cyclops at c4b4d20487ff855811f3d8de0592ab6871d70ff3 and compiled
# into the binary as a raw string literal.
exports_files(["data/bootparam_35bit_14lvl.json"])

genrule(
    name = "default_cyclops_parameters_inc",
    srcs = ["data/bootparam_35bit_14lvl.json"],
    outs = ["DefaultCyclopsParameters.inc"],
    cmd = "(echo 'R\"cyclops(' && cat $< && echo ')cyclops\"') > $@",
)

cc_library(
    name = "DefaultCyclopsParameters",
    srcs = [
        "DefaultCyclopsParameters.cpp",
        "DefaultCyclopsParameters.inc",
    ],
    hdrs = ["DefaultCyclopsParameters.h"],
    deps = [
        "@llvm-project//llvm:Support",
    ],
)
