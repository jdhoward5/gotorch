package ops

import (
	"math"
	"math/cmplx"

	"github.com/jdhoward5/gotorch/tensor"
)

// Basic arithmetic

// Add performs element-wise addition with broadcasting
func Add(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, tensor.ScalarAdd, ResultDType(a, b))
}

// AddScalar adds a scalar to each element
func AddScalar(t *tensor.Tensor, s tensor.Scalar) *tensor.Tensor {
	return applyBinaryScalar(t, s, tensor.ScalarAdd, t.DType())
}

// Sub performs element-wise subtraction with broadcasting
func Sub(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, tensor.ScalarSub, ResultDType(a, b))
}

// SubScalar subtracts a scalar from each element
func SubScalar(t *tensor.Tensor, s tensor.Scalar) *tensor.Tensor {
	return applyBinaryScalar(t, s, tensor.ScalarSub, t.DType())
}

// Mul performs element-wise multiplication with broadcasting
func Mul(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, tensor.ScalarMul, ResultDType(a, b))
}

// MulScalar multiplies each element by a scalar
func MulScalar(t *tensor.Tensor, s tensor.Scalar) *tensor.Tensor {
	return applyBinaryScalar(t, s, tensor.ScalarMul, t.DType())
}

// Div performs element-wise division with broadcasting
func Div(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	outDType := promoteToFloat(ResultDType(a, b))
	return applyBinary(a, b, tensor.ScalarDiv, outDType)
}

// DivScalar divides each element by a scalar
func DivScalar(t *tensor.Tensor, s tensor.Scalar) *tensor.Tensor {
	outDType := promoteToFloat(t.DType())
	return applyBinaryScalar(t, s, tensor.ScalarDiv, outDType)
}

// FloorDiv performs element-wise floor division
func FloorDiv(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Floor(x.Float64() / y.Float64()))
	}, ResultDType(a, b))
}

// Mod performs element-wise modulo
func Mod(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Mod(x.Float64(), y.Float64()))
	}, ResultDType(a, b))
}

// Remainder performs element-wise remainder (same sign as divisor)
func Remainder(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Remainder(x.Float64(), y.Float64()))
	}, ResultDType(a, b))
}

// Power operations

// Pow performs element-wise power with broadcasting
func Pow(base, exp *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(base, exp, func(b, e tensor.Scalar) tensor.Scalar {
		if b.IsComplex() || e.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Pow(b.Complex128(), e.Complex128()))
		}
		return tensor.NewScalarFloat(math.Pow(b.Float64(), e.Float64()))
	}, promoteToFloat(ResultDType(base, exp)))
}

// PowScalar raises each element to a scalar power
func PowScalar(t *tensor.Tensor, exp float64) *tensor.Tensor {
	return applyBinaryScalar(t, tensor.NewScalarFloat(exp), func(b, e tensor.Scalar) tensor.Scalar {
		if b.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Pow(b.Complex128(), complex(e.Float64(), 0)))
		}
		return tensor.NewScalarFloat(math.Pow(b.Float64(), e.Float64()))
	}, promoteToFloat(t.DType()))
}

// Min/max operations

// Maximum returns element-wise maximum with broadcasting
func Maximum(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() >= y.Float64() {
			return x
		}
		return y
	}, ResultDType(a, b))
}

// Minimum returns element-wise minimum with broadcasting
func Minimum(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() <= y.Float64() {
			return x
		}
		return y
	}, ResultDType(a, b))
}

// Clamp clamps values to [min, max]
func Clamp(input *tensor.Tensor, min, max float64) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		if v < min {
			return tensor.NewScalarFloat(min)
		}
		if v > max {
			return tensor.NewScalarFloat(max)
		}
		return s
	}, input.DType())
}

// ClampMin clamps values to be >= min
func ClampMin(input *tensor.Tensor, min float64) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		if v < min {
			return tensor.NewScalarFloat(min)
		}
		return s
	}, input.DType())
}

// ClampMax clamps values to be <= max
func ClampMax(input *tensor.Tensor, max float64) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		if v > max {
			return tensor.NewScalarFloat(max)
		}
		return s
	}, input.DType())
}

// Atan2 and Hypot

// Atan2 returns the arc tangent of y/x considering the quadrant
func Atan2(y, x *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(y, x, func(yv, xv tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Atan2(yv.Float64(), xv.Float64()))
	}, promoteToFloat(ResultDType(y, x)))
}

// Hypot returns sqrt(x^2 + y^2) without overflow
func Hypot(x, y *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(x, y, func(xv, yv tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Hypot(xv.Float64(), yv.Float64()))
	}, promoteToFloat(ResultDType(x, y)))
}

// Logical/bitwise operations (for boolean/int tensors)

// LogicalAnd returns element-wise logical AND
func LogicalAnd(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() != 0 && y.Float64() != 0 {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// LogicalOr returns element-wise logical OR
func LogicalOr(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		if x.Float64() != 0 || y.Float64() != 0 {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// LogicalXor returns element-wise logical XOR
func LogicalXor(a, b *tensor.Tensor) (*tensor.Tensor, error) {
	return applyBinary(a, b, func(x, y tensor.Scalar) tensor.Scalar {
		xBool := x.Float64() != 0
		yBool := y.Float64() != 0
		if xBool != yBool {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}

// LogicalNot returns element-wise logical NOT
func LogicalNot(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.Float64() == 0 {
			return tensor.NewScalarFloat(1)
		}
		return tensor.NewScalarFloat(0)
	}, tensor.Bool)
}
