load("@heir//tests/llvm_runner:llvm_runner.bzl", "llvm_runner_test")

package(default_applicable_licenses = ["@heir//:license"])

llvm_runner_test(
    name = "expand_shape_split_test",
    heir_opt_flags = [
        "--mlir-to-plaintext-backend",
    ],
    main_c_src = "expand_shape_split_test.cpp",
    mlir_src = "expand_shape_split.mlir",
)
