package ops

import "github.com/jdhoward5/gotorch/tensor"

// Comparison Operations (return bool tensor)

// Eq returns element-wise equality comparison
func Eq(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if tensor.ScalarEqual(x, y) {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// Ne returns element-wise not-equal comparison
func Ne(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if !tensor.ScalarEqual(x, y) {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// Lt returns element-wise less-than comparison
func Lt(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() < y.Float64() {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// Le returns element-wise less-than-or-equal comparison
func Le(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() <= y.Float64() {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// Gt returns element-wise greater-than comparison
func Gt(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() > y.Float64() {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// Ge returns element-wise greater-than-or-equal comparison
func Ge(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() >= y.Float64() {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// Scalar comparison versions

// EqScalar compares each element to a scalar
func EqScalar(t *tensor.Tensor, s tensor.Scalar) *tensor.Tensor {
	return applyBinaryScalar(t, s, func(x, y tensor.Scalar) tensor.Scalar {
		if tensor.ScalarEqual(x, y) {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// LtScalar compares each element to a scalar (less than)
func LtScalar(t *tensor.Tensor, s tensor.Scalar) *tensor.Tensor {
	return applyBinaryScalar(t, s, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() < y.Float64() {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// GtScalar compares each element to a scalar (greater than)
func GtScalar(t *tensor.Tensor, s tensor.Scalar) *tensor.Tensor {
	return applyBinaryScalar(t, s, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() > y.Float64() {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// Conditional section

// Where selects elements from x or y based on condition
// result[i] = x[i] if condition[i] else y[i]
func Where(condition, x, y *tensor.Tensor) (*tensor.Tensor, error) {
	// First broadcast condition, x, and y to common shape
	condShape := condition.Shape()
	xShape := x.Shape()
	yShape := y.Shape()

	// Broadcast x and y shapes
	xyShape, err := BroadcastShapes(xShape, yShape)
	if err != nil {
		return nil, err
	}

	// Broadcast with condition
	resultShape, err := BroadcastShapes(condShape, xyShape)
	if err != nil {
		return nil, err
	}

	condExp := broadcastTo(condition, resultShape)
	xExp := broadcastTo(x, resultShape)
	yExp := broadcastTo(y, resultShape)

	outDType := tensor.PromoteTypes(x.DType(), y.DType())
	result := tensor.NewTensor(resultShape, outDType)

	condExp.ForEach(func(flatIdx int, indices []int, condVal tensor.Scalar) {
		if condVal.Float64() != 0 {
			result.SetItem(indices, xExp.GetItem(indices))
		} else {
			result.SetItem(indices, yExp.GetItem(indices))
		}
	})

	return result, nil
}

// WhereScalar is like Where but with scalar x and y values
func WhereScalar(condition *tensor.Tensor, x, y tensor.Scalar, dtype tensor.DType) *tensor.Tensor {
	result := tensor.NewTensor(condition.Shape(), dtype)

	condition.ForEach(func(flatIdx int, indices []int, condVal tensor.Scalar) {
		if condVal.Float64() != 0 {
			result.SetItem(indices, x)
		} else {
			result.SetItem(indices, y)
		}
	})

	return result
}

// Approximate equality

// AllClose checks if all elements are approximately equal
func AllClose(a, b *tensor.Tensor, rtol, atol float64) bool {
	if a.Numel() != b.Numel() {
		return false
	}

	// Check shapes match after broadcasting
	aExp, bExp, err := BroadcastTensors(a, b)
	if err != nil {
		return false
	}

	allClose := true
	aExp.ForEach(func(flatIdx int, indices []int, aVal tensor.Scalar) {
		bVal := bExp.GetItem(indices)
		if !tensor.ScalarClose(aVal, bVal, rtol, atol) {
			allClose = false
		}
	})

	return allClose
}

// IsClose returns element-wise approximate equality
func IsClose(a, b *tensor.Tensor, rtol, atol float64) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if tensor.ScalarClose(x, y, rtol, atol) {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}
