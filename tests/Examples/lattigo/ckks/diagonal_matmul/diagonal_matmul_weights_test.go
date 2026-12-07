package diagonalmatmulweights

import (
	"math"
	"math/rand"
	"testing"
)

// The weights of diagonal_matmul_weights.mlir, in the closed form that its
// comment gives.
func weightW(k, j int) float64 { return float64((3*k+5*j)%11-5) / 8.0 }
func weightV(j, l int) float64 { return float64((2*j+3*l)%7-3) / 8.0 }

// Y = (X * W + 0.5) * V, with X 12x16 secret, W 16x20 and V 20x8.
func TestDiagonalMatmulWeights(t *testing.T) {
	const m, n, p, r = 12, 16, 20, 8
	evaluator, params, ecd, enc, dec := Diagonal_matmul_weights__configure()

	rng := rand.New(rand.NewSource(20261204))
	x := make([]float32, m*n)
	for i := range x {
		x[i] = 2*rng.Float32() - 1
	}

	hidden := make([]float64, m*p)
	for i := 0; i < m; i++ {
		for j := 0; j < p; j++ {
			hidden[i*p+j] = 0.5
			for k := 0; k < n; k++ {
				hidden[i*p+j] += float64(x[i*n+k]) * weightW(k, j)
			}
		}
	}

	ct := Diagonal_matmul_weights__encrypt__arg0(evaluator, params, ecd, enc, x)
	resultCt := Diagonal_matmul_weights(evaluator, params, ecd, ct)
	result := Diagonal_matmul_weights__decrypt__result0(evaluator, params, ecd, dec, resultCt)

	// The outputs have a magnitude of about 10; a wrong diagonal or rotation
	// gives errors of the size of the weights.
	const tolerance = 1e-2
	for i := 0; i < m; i++ {
		for l := 0; l < r; l++ {
			expected := 0.0
			for j := 0; j < p; j++ {
				expected += hidden[i*p+j] * weightV(j, l)
			}
			if got := float64(result[i*r+l]); math.Abs(got-expected) > tolerance {
				t.Errorf("(%d, %d): got %.4f, expected %.4f", i, l, got, expected)
			}
		}
	}
}
