package diagonalmatmulweightsptct

import (
	"math"
	"math/rand"
	"testing"
)

// The weight of diagonal_matmul_weights_pt_ct.mlir, in the closed form that
// its comment gives.
func weightA(i, r int) float64 { return float64((7*i+2*r)%9-4) / 8.0 }

// Y = A * X, with A 6x12 and X 12x16 secret.
func TestDiagonalMatmulWeightsPtCt(t *testing.T) {
	const q, m, n = 6, 12, 16
	evaluator, params, ecd, enc, dec := Diagonal_matmul_weights_pt_ct__configure()

	rng := rand.New(rand.NewSource(20261204))
	x := make([]float32, m*n)
	for i := range x {
		x[i] = 2*rng.Float32() - 1
	}

	ct := Diagonal_matmul_weights_pt_ct__encrypt__arg0(evaluator, params, ecd, enc, x)
	resultCt := Diagonal_matmul_weights_pt_ct(evaluator, params, ecd, ct)
	result := Diagonal_matmul_weights_pt_ct__decrypt__result0(evaluator, params, ecd, dec, resultCt)

	const tolerance = 1e-2
	for i := 0; i < q; i++ {
		for j := 0; j < n; j++ {
			expected := 0.0
			for r := 0; r < m; r++ {
				expected += weightA(i, r) * float64(x[r*n+j])
			}
			if got := float64(result[i*n+j]); math.Abs(got-expected) > tolerance {
				t.Errorf("(%d, %d): got %.4f, expected %.4f", i, j, got, expected)
			}
		}
	}
}
