package ops

import (
	"fmt"

	"github.com/jdhoward5/gotorch/tensor"
)

// Matrix Multiplication

// Matmul performs matrix multiplication with broadcasting
// Supports:
// - 1D @ 1D -> scalar (dot product)
// - 2D @ 2D -> 2D (matrix multiply)
// - 1D @ 2D -> 1D (vector @ matrix)
// - 2D @ 1D -> 1D (matrix @ vector)
// - ND @ ND -> ND (batched matmul)
func Matmul(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	aDim := a.Dim()
	bDim := b.Dim()

	// Dot product
	if aDim == 1 && bDim == 1 {
		return dot(a, b)
	}

	// Matrix-vector
	if aDim == 2 && bDim == 1 {
		return mv(a, b)
	}

	// Vector-matrix
	if aDim == 1 && bDim == 2 {
		// Treat 1D as a row vector, result is 1D
		aExp := a.Unsqueeze(0)
		result, err := mm(aExp, b)
		if err != nil {
			return nil, err
		}
		return result.Squeeze(), nil
	}

	// Matrix-matrix
	if aDim == 2 && bDim == 2 {
		return mm(a, b)
	}

	// Batched matmul
	return bmm(a, b)
}

// Dot computes the dot product of two 1D tensors
func Dot(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return dot(a, b)
}

func dot(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	if a.Dim() != 1 || b.Dim() != 1 {
		return nil, fmt.Errorf("dot requires 1D tensors, got %dD and %dD", a.Dim(), b.Dim())
	}
	if a.Size(0) != b.Size(0) {
		return nil, fmt.Errorf("dot: size mismatch %d vs %d", a.Size(0), b.Size(0))
	}

	outDType := ResultDType(a, b)
	result := tensor.NewScalarFloat(0)
	if outDType.IsComplex() {
		result = tensor.NewScalarComplex(0)
	}

	for i := 0; i < a.Size(0); i++ {
		aVal := a.GetItem([]int{i})
		bVal := b.GetItem([]int{i})
		result = tensor.ScalarAdd(result, tensor.ScalarMul(aVal, bVal))
	}

	return tensor.ScalarTensor(result, outDType), nil
}

// MV computes matrix-vector multiplication
func MV(mat, vec *tensor.Tensor) (*tensor.Tensor, error) {
	return mv(mat, vec)
}

func mv(mat, vec *tensor.Tensor) (*tensor.Tensor, error) {
	if mat.Dim() != 2 {
		return nil, fmt.Errorf("mv: matrix must be 2D, got %dD", mat.Dim())
	}
	if vec.Dim() != 1 {
		return nil, fmt.Errorf("mv: vector must be 1D, got %dD", vec.Dim())
	}

	m, k := mat.Size(0), mat.Size(1)
	if vec.Size(0) != k {
		return nil, fmt.Errorf("mv: size mismatch: matrix [%d, %d] @ vector [%d]", m, k, vec.Size(0))
	}

	outDType := ResultDType(mat, vec)
	result := tensor.NewTensor([]int{m}, outDType)

	for i := 0; i < m; i++ {
		sum := tensor.NewScalarFloat(0)
		if outDType.IsComplex() {
			sum = tensor.NewScalarComplex(0)
		}

		for j := 0; j < k; j++ {
			aVal := mat.GetItem([]int{i, j})
			bVal := vec.GetItem([]int{j})
			sum = tensor.ScalarAdd(sum, tensor.ScalarMul(aVal, bVal))
		}
		result.SetItem([]int{i}, sum)
	}

	return result, nil
}

// MM computes matrix-matrix multiplication (2D @ 2D)
func MM(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return mm(a, b)
}

func mm(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	if a.Dim() != 2 || b.Dim() != 2 {
		return nil, fmt.Errorf("mm requires 2D tensors, got %dD and %dD", a.Dim(), b.Dim())
	}

	m, k1 := a.Size(0), a.Size(1)
	k2, n := b.Size(0), b.Size(1)

	if k1 != k2 {
		return nil, fmt.Errorf("mm: inner dimensions must match: [%d, %d] @ [%d, %d]", m, k1, k2, n)
	}

	outDType := ResultDType(a, b)
	result := tensor.NewTensor([]int{m, n}, outDType)

	// Basic O(n^3) impementation
	// TODO: Optimize with BLAS or something
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			sum := tensor.NewScalarFloat(0)
			if outDType.IsComplex() {
				sum = tensor.NewScalarComplex(0)
			}

			for k := 0; k < k1; k++ {
				aVal := a.GetItem([]int{i, k})
				bVal := b.GetItem([]int{k, j})
				sum = tensor.ScalarAdd(sum, tensor.ScalarMul(aVal, bVal))
			}
			result.SetItem([]int{i, j}, sum)
		}
	}

	return result, nil
}

// BMM computes batched matrix multiplication
func BMM(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return bmm(a, b)
}

func bmm(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	// Handle broadcasting for batch dimensions
	aDim := a.Dim()
	bDim := b.Dim()

	if aDim < 2 || bDim < 2 {
		return nil, fmt.Errorf("bmm requires at least 2D tensors")
	}

	// Extract batch and matrix dimensions
	aBatch := a.Shape()[:aDim-2]
	bBatch := b.Shape()[:bDim-2]
	aMatShape := a.Shape()[aDim-2:]
	bMatShape := b.Shape()[bDim-2:]

	// Broadcast batch dimensions
	batchShape, err := BroadcastShapes(aBatch, bBatch)
	if err != nil {
		return nil, fmt.Errorf("bmm: batch dimensions not broadcastable: %v", err)
	}

	// Check matrix dimensions
	m, k1 := aMatShape[0], aMatShape[1]
	k2, n := bMatShape[0], bMatShape[1]

	if k1 != k2 {
		return nil, fmt.Errorf("bmm: inner dimensions must match: [..., %d, %d] @ [..., %d, %d]",
			m, k1, k2, n)
	}

	// Output shape: batch + [m, n]
	outShape := append(batchShape, m, n)
	outDType := ResultDType(a, b)
	result := tensor.NewTensor(outShape, outDType)

	// Expand tensors for broadcasting
	aExpShape := append(batchShape, m, k1)
	bExpShape := append(batchShape, k2, n)

	aExp := expandBatchDims(a, aExpShape)
	bExp := expandBatchDims(b, bExpShape)

	// Iterate over batch dimensions
	batchNumel := 1
	for _, s := range batchShape {
		batchNumel *= s
	}

	for batch := 0; batch < batchNumel; batch++ {
		batchIdx := flatToMultiIndex(batch, batchShape)

		// Compute one matrix multiplication
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				sum := tensor.NewScalarFloat(0)
				if outDType.IsComplex() {
					sum = tensor.NewScalarComplex(0)
				}

				for k := 0; k < k1; k++ {
					aIdx := append(batchIdx, i, k)
					bIdx := append(batchIdx, k, j)
					aVal := aExp.GetItem(aIdx)
					bVal := bExp.GetItem(bIdx)
					sum = tensor.ScalarAdd(sum, tensor.ScalarMul(aVal, bVal))
				}

				outIdx := append(batchIdx, i, j)
				result.SetItem(outIdx, sum)
			}
		}
	}

	return result, nil
}

// expandBatchDims expands tensor to target shape (for batch broadcasting)
func expandBatchDims(t *tensor.Tensor, targetShape []int) *tensor.Tensor {
	tShape := t.Shape()
	if len(tShape) == len(targetShape) {
		return t.Expand(targetShape)
	}

	// Add leading dimensions
	expanded := t
	for i := 0; i < len(targetShape)-len(tShape); i++ {
		expanded = expanded.Unsqueeze(0)
	}
	return expanded.Expand(targetShape)
}

// Other linear algebra operations

// Outer computes the outer product of two 1D tensors
func Outer(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	if a.Dim() != 1 || b.Dim() != 1 {
		return nil, fmt.Errorf("outer requires 1D tensors")
	}

	m := a.Size(0)
	n := b.Size(0)
	outDType := ResultDType(a, b)
	result := tensor.NewTensor([]int{m, n}, outDType)

	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			aVal := a.GetItem([]int{i})
			bVal := b.GetItem([]int{j})
			result.SetItem([]int{i, j}, tensor.ScalarMul(aVal, bVal))
		}
	}

	return result, nil
}

// Trace computes the trace (sum of diagonal elements)
func Trace(input *tensor.Tensor) tensor.Scalar {
	if input.Dim() != 2 {
		panic("trace requires 2D tensor")
	}

	m := input.Size(0)
	n := input.Size(1)
	minDim := m
	if n < m {
		minDim = n
	}

	sum := tensor.NewScalarFloat(0)
	if input.DType().IsComplex() {
		sum = tensor.NewScalarComplex(0)
	}

	for i := 0; i < minDim; i++ {
		sum = tensor.ScalarAdd(sum, input.GetItem([]int{i, i}))
	}

	return sum
}

// Diag extracts or creates a diagonal matrix
func Diag(input *tensor.Tensor, diagonal int) *tensor.Tensor {
	if input.Dim() == 1 {
		// Create diagonal matrix from 1D tensor
		n := input.Size(0)
		size := n + abs(diagonal)
		result := tensor.Zeros([]int{size, size}, input.DType())

		for i := 0; i < n; i++ {
			row := i
			col := i
			if diagonal >= 0 {
				col += diagonal
			} else {
				row -= diagonal
			}
			result.SetItem([]int{row, col}, input.GetItem([]int{i}))
		}
		return result
	}

	if input.Dim() == 2 {
		// Extract diagonal from 2D tensor
		m, n := input.Size(0), input.Size(1)
		var length int
		var startRow, startCol int

		if diagonal >= 0 {
			startCol = diagonal
			length = min(m, n-diagonal)
		} else {
			startRow = -diagonal
			length = min(m+diagonal, n)
		}

		if length <= 0 {
			return tensor.NewTensor([]int{0}, input.DType())
		}

		result := tensor.NewTensor([]int{length}, input.DType())
		for i := 0; i < length; i++ {
			result.SetItem([]int{i}, input.GetItem([]int{startRow + i, startCol + i}))
		}
		return result
	}

	panic("diag requires 1D or 2D tensors")
}

// Tril returns the lower triangular part of a matrix
func Tril(input *tensor.Tensor, diagonal int) *tensor.Tensor {
	if input.Dim() != 2 {
		panic("tril requires 2D tensor")
	}

	result := tensor.Zeros(input.Shape(), input.DType())
	m, n := input.Size(0), input.Size(1)

	for i := 0; i < m; i++ {
		for j := 0; j < min(i+diagonal, n-1); j++ {
			if j >= 0 {
				result.SetItem([]int{i, j}, input.GetItem([]int{i, j}))
			}
		}
	}

	return result
}

// Triv returns the upper triangular part of a matrix
func Triv(input *tensor.Tensor, diagonal int) *tensor.Tensor {
	if input.Dim() != 2 {
		panic("triv requires a 2D tensor")
	}

	result := tensor.Zeros(input.Shape(), input.DType())
	m, n := input.Size(0), input.Size(1)

	for i := 0; i < m; i++ {
		for j := max(i+diagonal, 0); j < n; j++ {
			result.SetItem([]int{i, j}, input.GetItem([]int{i, j}))
		}
	}

	return result
}

// Helper functions
func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
