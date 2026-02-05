package ops

import (
	"math"
	"math/cmplx"

	"github.com/jdhoward5/gotorch/tensor"
)

// Sum

// Sum returns the sum of all elements
func Sum(input *tensor.Tensor) tensor.Scalar {
	acc := tensor.NewScalarFloat(0)
	if input.DType().IsComplex() {
		acc = tensor.NewScalarComplex(0)
	}

	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		acc = tensor.ScalarAdd(acc, val)
	})

	return acc
}

// SumDim returns the sum along a dimension
func SumDim(input *tensor.Tensor, dim int, keepdim bool) *tensor.Tensor {
	return reduceDim(input, dim, keepdim, tensor.NewScalarFloat(0),
		func(acc, val tensor.Scalar) tensor.Scalar {
			return tensor.ScalarAdd(acc, val)
		})
}

// SumDims returns the sum along multiple dimensions
func SumDims(input *tensor.Tensor, dims []int, keepdim bool) *tensor.Tensor {
	result := input
	// Sort dims in descending order to avoid index shifting
	sortedDims := make([]int, len(dims))
	copy(sortedDims, dims)
	for i := 0; i < len(sortedDims)-1; i++ {
		for j := i + 1; j < len(sortedDims); j++ {
			if sortedDims[i] < sortedDims[j] {
				sortedDims[i], sortedDims[j] = sortedDims[j], sortedDims[i]
			}
		}
	}

	for _, d := range sortedDims {
		result = SumDim(result, d, keepdim)
	}
	return result
}

// Mean

// Mean returns the mean of all elements
func Mean(input *tensor.Tensor) tensor.Scalar {
	sum := Sum(input)
	n := float64(input.Numel())
	return tensor.ScalarDiv(sum, tensor.NewScalarFloat(n))
}

// MeanDim returns the mean along a dimension
func MeanDim(input *tensor.Tensor, dim int, keepdim bool) *tensor.Tensor {
	sumResult := SumDim(input, dim, keepdim)
	n := float64(input.Size(normalizeDim(dim, input.Dim())))
	return applyUnary(sumResult, func(s tensor.Scalar) tensor.Scalar {
		return tensor.ScalarDiv(s, tensor.NewScalarFloat(n))
	}, promoteToFloat(input.DType()))
}

// Prod

// Prod returns the product of all elements
func Prod(input *tensor.Tensor) tensor.Scalar {
	acc := tensor.NewScalarFloat(1)
	if input.DType().IsComplex() {
		acc = tensor.NewScalarComplex(1)
	}

	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		acc = tensor.ScalarMul(acc, val)
	})

	return acc
}

// ProdDim returns the product along a dimension
func ProdDim(input *tensor.Tensor, dim int, keepdim bool) *tensor.Tensor {
	return reduceDim(input, dim, keepdim, tensor.NewScalarFloat(1),
		func(acc, val tensor.Scalar) tensor.Scalar {
			return tensor.ScalarMul(acc, val)
		})
}

// Max/Min

// Max returns the maximum value
func Max(input *tensor.Tensor) tensor.Scalar {
	if input.Numel() == 0 {
		return tensor.NewScalarFloat(math.Inf(-1))
	}

	max := input.GetItem(make([]int, input.Dim()))
	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		if val.Float64() > max.Float64() {
			max = val
		}
	})

	return max
}

// Min returns the minimum value
func Min(input *tensor.Tensor) tensor.Scalar {
	if input.Numel() == 0 {
		return tensor.NewScalarFloat(math.Inf(1))
	}

	min := input.GetItem(make([]int, input.Dim()))
	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		if val.Float64() < min.Float64() {
			min = val
		}
	})

	return min
}

// MaxDim returns the maximum values and indices along a dimension
func MaxDim(input *tensor.Tensor, dim int, keepdim bool) (*tensor.Tensor, *tensor.Tensor) {
	dim = normalizeDim(dim, input.Dim())
	outShape := computeReducedShape(input.Shape(), dim, keepdim)

	values := tensor.NewTensor(outShape, input.DType())
	indices := tensor.NewTensor(outShape, tensor.Int64)

	// Initialize with first elements
	iterateReduced(input, dim, func(outIndices, inIndices []int) {
		inIndices[dim] = 0
		values.SetItem(outIndices, input.GetItem(inIndices))
		indices.SetItem(outIndices, tensor.NewScalarFloat(0))
	})

	// Find max
	iterateReduced(input, dim, func(outIndices, inIndices []int) {
		for i := 1; i < input.Size(dim); i++ {
			inIndices[dim] = i
			val := input.GetItem(inIndices)
			if val.Float64() > values.GetItem(outIndices).Float64() {
				values.SetItem(outIndices, val)
				indices.SetItem(outIndices, tensor.NewScalarFloat(float64(i)))
			}
		}
	})

	return values, indices
}

// MinDim returns the minimum values and indices along a dimension
func MinDim(input *tensor.Tensor, dim int, keepdim bool) (*tensor.Tensor, *tensor.Tensor) {
	dim = normalizeDim(dim, input.Dim())
	outShape := computeReducedShape(input.Shape(), dim, keepdim)

	values := tensor.NewTensor(outShape, input.DType())
	indices := tensor.NewTensor(outShape, tensor.Int64)

	// Initialize with first elements
	iterateReduced(input, dim, func(outIndices, inIndices []int) {
		inIndices[dim] = 0
		values.SetItem(outIndices, input.GetItem(inIndices))
		indices.SetItem(outIndices, tensor.NewScalarFloat(0))
	})

	// Find min
	iterateReduced(input, dim, func(outIndices, inIndices []int) {
		for i := 1; i < input.Size(dim); i++ {
			inIndices[dim] = i
			val := input.GetItem(inIndices)
			if val.Float64() < values.GetItem(outIndices).Float64() {
				values.SetItem(outIndices, val)
				indices.SetItem(outIndices, tensor.NewScalarFloat(float64(i)))
			}
		}
	})

	return values, indices
}

// Argmax/Argmin

// Argmax returns the index of the maximum value
func Argmax(input *tensor.Tensor) int {
	if input.Numel() == 0 {
		panic("argmax of empty tensor")
	}

	maxIdx := 0
	maxVal := math.Inf(-1)
	idx := 0

	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		if val.Float64() > maxVal {
			maxVal = val.Float64()
			maxIdx = idx
		}
		idx++
	})

	return maxIdx
}

// Argmin returns the index of the minimum value
func Argmin(input *tensor.Tensor) int {
	if input.Numel() == 0 {
		panic("argmin of empty tensor")
	}

	minIdx := 0
	minVal := math.Inf(1)
	idx := 0

	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		if val.Float64() < minVal {
			minVal = val.Float64()
			minIdx = idx
		}
		idx++
	})

	return minIdx
}

// ArgmaxDim returns the indices of maximum values along a dimension
func ArgmaxDim(input *tensor.Tensor, dim int, keepdim bool) *tensor.Tensor {
	_, indices := MaxDim(input, dim, keepdim)
	return indices
}

// ArgminDim returns the indices of minimum values along a dimension
func ArgminDim(input *tensor.Tensor, dim int, keepdim bool) *tensor.Tensor {
	_, indices := MinDim(input, dim, keepdim)
	return indices
}

// Variance and Standard Deviation

// Var returns the variance of all elements
func Var(input *tensor.Tensor, unbiased bool) tensor.Scalar {
	mean := Mean(input)
	n := float64(input.Numel())

	sumSq := tensor.NewScalarFloat(0)
	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		diff := tensor.ScalarSub(val, mean)
		sq := tensor.ScalarMul(diff, diff)
		sumSq = tensor.ScalarAdd(sumSq, sq)
	})

	denom := n
	if unbiased && n > 1 {
		denom = n - 1
	}

	return tensor.ScalarDiv(sumSq, tensor.NewScalarFloat(denom))
}

// Std returns the standard deviation of all elements
func Std(input *tensor.Tensor, unbiased bool) tensor.Scalar {
	variance := Var(input, unbiased)
	return tensor.NewScalarFloat(math.Sqrt(variance.Float64()))
}

// All/Any (boolean reductions)

// All returns true if all elements are non-zero
func All(input *tensor.Tensor) bool {
	result := true
	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		if val.Float64() == 0 {
			result = false
		}
	})
	return result
}

// Any returns true if any element is non-zero
func Any(input *tensor.Tensor) bool {
	result := false
	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		if val.Float64() != 0 {
			result = true
		}
	})
	return result
}

// Norm

// Norm computes the p-norm
func Norm(input *tensor.Tensor, p float64) tensor.Scalar {
	if p == math.Inf(1) {
		return Max(Abs(input))
	}
	if p == math.Inf(-1) {
		return Min(Abs(input))
	}

	sum := 0.0
	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		absVal := math.Abs(val.Float64())
		if input.DType().IsComplex() {
			absVal = cmplx.Abs(val.Complex128())
		}
		sum += math.Pow(absVal, p)
	})

	return tensor.NewScalarFloat(math.Pow(sum, 1.0/p))
}

// Helper functions

func normalizeDim(dim, ndim int) int {
	if dim < 0 {
		dim = ndim + dim
	}
	return dim
}

func computeReducedShape(shape []int, dim int, keepdim bool) []int {
	if keepdim {
		result := make([]int, len(shape))
		copy(result, shape)
		result[dim] = 1
		return result
	}

	result := make([]int, len(shape)-1)
	copy(result[:dim], shape[:dim])
	copy(result[dim:], shape[dim+1:])
	return result
}

// reduceDim performs a reduction along a dimension
func reduceDim(input *tensor.Tensor, dim int, keepdim bool, init tensor.Scalar, op func(acc, val tensor.Scalar) tensor.Scalar) *tensor.Tensor {
	dim = normalizeDim(dim, input.Dim())
	outShape := computeReducedShape(input.Shape(), dim, keepdim)

	result := tensor.NewTensor(outShape, input.DType())

	// Initialize result
	result.ForEach(func(flatIdx int, indices []int, _ tensor.Scalar) {
		result.SetItem(indices, init)
	})

	// Perform reduction
	iterateReduced(input, dim, func(outIndices, inIndices []int) {
		for i := 0; i < input.Size(dim); i++ {
			inIndices[dim] = i
			val := input.GetItem(inIndices)
			acc := result.GetItem(outIndices)
			result.SetItem(outIndices, op(acc, val))
		}
	})

	return result
}

func iterateReduced(input *tensor.Tensor, dim int, fn func(outIndices, inIndices []int)) {
	shape := input.Shape()
	outShape := computeReducedShape(shape, dim, false)

	outIndices := make([]int, len(outShape))
	inIndices := make([]int, len(shape))

	for {
		// Map output indices to input indices
		for i := 0; i < dim; i++ {
			inIndices[i] = outIndices[i]
		}
		for i := dim; i < len(outIndices); i++ {
			inIndices[i+1] = outIndices[i]
		}

		fn(outIndices, inIndices)

		// Increment output indices
		if !incrementIndices(outIndices, outShape) {
			break
		}
	}
}
