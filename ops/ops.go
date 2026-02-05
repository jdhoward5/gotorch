package ops

import (
	"fmt"

	"github.com/jdhoward5/gotorch/tensor"
)

// Broadcasting utilities

// BroadcastShapes computes the result shape from broadcasting the two shapes.
// Returns the broadcast shape and an error if shapes are incompatible
func BroadcastShapes(a, b []int) ([]int, error) {
	// Pad shorter shape with 1s on the left
	maxDim := len(a)
	if len(b) > maxDim {
		maxDim = len(b)
	}

	result := make([]int, maxDim)

	for i := 0; i < maxDim; i++ {
		// Get dimensions from right to left
		ai := 1
		bi := 1
		if i < len(a) {
			ai = a[len(a)-1-i]
		}
		if i < len(b) {
			bi = b[len(b)-1-i]
		}

		if ai == bi {
			result[maxDim-1-i] = ai
		} else if ai == 1 {
			result[maxDim-1-i] = bi
		} else if bi == 1 {
			result[maxDim-1-i] = ai
		} else {
			return nil, fmt.Errorf("shapes %v and %v are not broadcastable", a, b)
		}
	}

	return result, nil
}

// BroadcastTensors expands tensors to a common shape
func BroadcastTensors(a, b *tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	resultsShape, err := BroadcastShapes(a.Shape(), b.Shape())
	if err != nil {
		return nil, nil, err
	}

	aExp := broadcastTo(a, resultsShape)
	bExp := broadcastTo(b, resultsShape)

	return aExp, bExp, nil
}

// broadcastTo expands a tensor to the target shape using Expand
func broadcastTo(t *tensor.Tensor, shape []int) *tensor.Tensor {
	// Add leading dimensions if needed
	tShape := t.Shape()
	if len(tShape) < len(shape) {
		// Unsqueeze leading dimensions
		expanded := t
		for i := 0; i < len(shape)-len(tShape); i++ {
			expanded = expanded.Unsqueeze(0)
		}
		return expanded.Expand(shape)
	}
	return t.Expand(shape)
}

// Result dtype computation

// ResultDType computes the output dtype for an operation
func ResultDType(a, b *tensor.Tensor) tensor.DType {
	return tensor.PromoteTypes(a.DType(), b.DType())
}

// Iteration helpers for element-wise operations

// UnaryOp applies a function to each element
type UnaryScalarOp func(tensor.Scalar) tensor.Scalar

// BinaryScalarOp applies a function to pairs of elements
type BinaryScalarOp func(tensor.Scalar, tensor.Scalar) tensor.Scalar

// ReduceScalarOp combines elements
type ReduceScalarOp func(acc, val tensor.Scalar) tensor.Scalar

// applyUnary applies a unary operation element-wise
func applyUnary(input *tensor.Tensor, op UnaryScalarOp, outDType tensor.DType) *tensor.Tensor {
	result := tensor.NewTensor(input.Shape(), outDType)

	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		result.SetItem(indices, op(val))
	})

	return result
}

// applyUnaryInPlace applies a unary operation in-place
func applyUnaryInPlace(input *tensor.Tensor, op UnaryScalarOp) {
	input.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		input.SetItem(indices, op(val))
	})
}

// applyBinary applies a binary operation element-wise with broadcasting
func applyBinary(a, b *tensor.Tensor, op BinaryScalarOp, outDType tensor.DType) (*tensor.Tensor, error) {
	// Broadcast to a common shape
	aExp, bExp, err := BroadcastTensors(a, b)
	if err != nil {
		return nil, err
	}

	result := tensor.NewTensor(aExp.Shape(), outDType)

	aExp.ForEach(func(flatIdx int, indices []int, aVal tensor.Scalar) {
		bVal := bExp.GetItem(indices)
		result.SetItem(indices, op(aVal, bVal))
	})

	return result, nil
}

// applyBinaryScalar applies a binary operation with a scalar
func applyBinaryScalar(t *tensor.Tensor, s tensor.Scalar, op BinaryScalarOp, outDType tensor.DType) *tensor.Tensor {
	result := tensor.NewTensor(t.Shape(), outDType)

	t.ForEach(func(flatIdx int, indices []int, val tensor.Scalar) {
		result.SetItem(indices, op(val, s))
	})

	return result
}

// Index Utilities

// incrementIndices increments multi-dimensional indices in row-major order
func incrementIndices(indices []int, shape []int) bool {
	for dim := len(shape) - 1; dim >= 0; dim-- {
		indices[dim]++
		if indices[dim] < shape[dim] {
			return true
		}
		indices[dim] = 0
	}
	return false
}

// flatToMultiIndex converts flat index to multi-dimensional indices
func flatToMultiIndex(flatIdx int, shape []int) []int {
	indices := make([]int, len(shape))
	for i := len(shape) - 1; i >= 0; i-- {
		indices[i] = flatIdx % shape[i]
		flatIdx /= shape[i]
	}
	return indices
}

// multiToFlatIndex converts multi-dimensional indices to flat index
func multiToFlatIndex(indices []int, shape []int) int {
	flat := 0
	multiplier := 1
	for i := len(shape) - 1; i >= 0; i-- {
		flat += indices[i] * multiplier
		multiplier *= shape[i]
	}
	return flat
}
