load("@heir//tests/llvm_runner:llvm_runner.bzl", "llvm_runner_test")

package(default_applicable_licenses = ["@heir//:license"])

llvm_runner_test(
    name = "diagonal_matmul_test",
    heir_opt_flags = [
        "--mlir-to-plaintext-backend=plaintext-size=2048",
    ],
    main_c_src = "diagonal_matmul_test.cpp",
    mlir_src = "@heir//tests/Examples/common:diagonal_matmul.mlir",
)

llvm_runner_test(
    name = "diagonal_matmul_pt_ct_test",
    heir_opt_flags = [
        "--mlir-to-plaintext-backend=plaintext-size=2048",
    ],
    main_c_src = "diagonal_matmul_pt_ct_test.cpp",
    mlir_src = "@heir//tests/Examples/common:diagonal_matmul_pt_ct.mlir",
)

llvm_runner_test(
    name = "diagonal_matmul_chain_test",
    heir_opt_flags = [
        "--mlir-to-plaintext-backend=plaintext-size=2048",
    ],
    main_c_src = "diagonal_matmul_chain_test.cpp",
    mlir_src = "@heir//tests/Examples/common:diagonal_matmul_chain.mlir",
)
