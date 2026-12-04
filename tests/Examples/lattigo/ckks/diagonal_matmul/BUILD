load("@heir//tests/Examples/lattigo:test.bzl", "heir_lattigo_lib")
load("@rules_go//go:def.bzl", "go_test")

package(default_applicable_licenses = ["@heir//:license"])

# Ciphertext-plaintext matmuls with resource weights. Lattigo has
# kernel.linear_transform, so each matmul takes the compact linear transform
# over the sparse packed weights.

heir_lattigo_lib(
    name = "diagonal_matmul_weights",
    go_library_name = "diagonalmatmulweights",
    heir_opt_flags = [
        "--annotate-module=backend=lattigo scheme=ckks",
        "--torch-linalg-to-ckks=min-slot-count=4096 scaling-mod-bits=45 first-mod-bits=60",
        "--scheme-to-lattigo",
    ],
    mlir_src = "@heir//tests/Examples/common:diagonal_matmul_weights.mlir",
)

go_test(
    name = "diagonal_matmul_weights_test",
    srcs = ["diagonal_matmul_weights_test.go"],
    embed = [":diagonalmatmulweights"],
)

heir_lattigo_lib(
    name = "diagonal_matmul_weights_pt_ct",
    go_library_name = "diagonalmatmulweightsptct",
    heir_opt_flags = [
        "--annotate-module=backend=lattigo scheme=ckks",
        "--torch-linalg-to-ckks=min-slot-count=4096 scaling-mod-bits=45 first-mod-bits=60",
        "--scheme-to-lattigo",
    ],
    mlir_src = "@heir//tests/Examples/common:diagonal_matmul_weights_pt_ct.mlir",
)

go_test(
    name = "diagonal_matmul_weights_pt_ct_test",
    srcs = ["diagonal_matmul_weights_pt_ct_test.go"],
    embed = [":diagonalmatmulweightsptct"],
)
