package ops

import (
	"math"
	"math/cmplx"

	"github.com/jdhoward5/gotorch/tensor"
)

// Basic unary operations

// Neg returns the negation of a tensor
func Neg(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, tensor.ScalarNeg, input.DType())
}

// Abs returns the absolute value
func Abs(input *tensor.Tensor) *tensor.Tensor {
	outDType := input.DType()
	if input.DType().IsComplex() {
		// Abs of a complex returns real
		outDType = input.DType().ToReal()
	}

	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarFloat(cmplx.Abs(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Abs(s.Float64()))
	}, outDType)
}

// Sign returns the sign of each element (-1, 0, or 1)
func Sign(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		if v > 0 {
			return tensor.NewScalarFloat(1)
		} else if v < 0 {
			return tensor.NewScalarFloat(-1)
		}
		return tensor.NewScalarFloat(0)
	}, input.DType())
}

// Rounding Operations

// Floor returns the floor of each element
func Floor(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Floor(s.Float64()))
	}, input.DType())
}

// Ceil returns the ceiling of each element
func Ceil(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Ceil(s.Float64()))
	}, input.DType())
}

// Round returns the rounded value of each element
func Round(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Round(s.Float64()))
	}, input.DType())
}

// Trunc truncates each element toward zero
func Trunc(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Trunc(s.Float64()))
	}, input.DType())
}

// Frac returns the fractional part of each element
func Frac(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		return tensor.NewScalarFloat(v - math.Trunc(v))
	}, input.DType())
}

// Exponential and logarithmic

// Exp returns e^x for each element
func Exp(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Exp(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Exp(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Exp2 returns 2^x for each element
func Exp2(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Exp2(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Expm1 returns e^x - 1 (accurate for small x)
func Expm1(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Expm1(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Log returns the natural logarithm
func Log(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Log(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Log(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Log2 returns the base-2 logarithm
func Log2(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Log2(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Log10 returns the base-10 logarithm
func Log10(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Log10(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Log1p returns log(1+x) (accurate for small x)
func Log1p(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(math.Log1p(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Power and roots

// Sqrt returns the square root
func Sqrt(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Sqrt(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Sqrt(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Rsqrt returns 1/sqrt(x)
func Rsqrt(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(1.0 / math.Sqrt(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Square returns x^2
func Square(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			c := s.Complex128()
			return tensor.NewScalarComplex(c * c)
		}
		v := s.Float64()
		return tensor.NewScalarFloat(v * v)
	}, input.DType())
}

// Reciprocal returns 1/x
func Reciprocal(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(1.0 / s.Complex128())
		}
		return tensor.NewScalarFloat(1.0 / s.Float64())
	}, promoteToFloat(input.DType()))
}

// Trigonometry

// Sin returns the sine
func Sin(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Sin(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Sin(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Cos returns the cosine
func Cos(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Cos(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Cos(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Tan returns the tangent
func Tan(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Tan(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Tan(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Asin returns the arcsine
func Asin(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Asin(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Asin(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Acos returns the arc cosine
func Acos(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Acos(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Acos(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Atan returns the arc tangent
func Atan(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Atan(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Atan(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Hyperbolic functions

// Sinh returns the hyperbolic sine
func Sinh(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Sinh(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Sinh(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Cosh returns the hyperbolic cosine
func Cosh(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Cosh(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Cosh(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Tanh returns the hyperbolic tangent
func Tanh(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarComplex(cmplx.Tanh(s.Complex128()))
		}
		return tensor.NewScalarFloat(math.Tanh(s.Float64()))
	}, promoteToFloat(input.DType()))
}

// Activation functions (for neural nets)

// Sigmoid returns 1 / (1 + exp(-x))
func Sigmoid(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		return tensor.NewScalarFloat(1.0 / (1.0 + math.Exp(-v)))
	}, promoteToFloat(input.DType()))
}

// Relu returns max(0, x)
func Relu(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		if v > 0 {
			return s
		}
		return tensor.NewScalarFloat(0)
	}, input.DType())
}

// LeakyRelu returns max(negative_slope * x, x)
func LeakyRelu(input *tensor.Tensor, negativeSlope float64) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		if v >= 0 {
			return s
		}
		return tensor.NewScalarFloat(negativeSlope * v)
	}, input.DType())
}

// Softplus returns log(1 + exp(x))
func Softplus(input *tensor.Tensor, beta, threshold float64) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		if v*beta > threshold {
			return s
		}
		return tensor.NewScalarFloat(math.Log1p(math.Exp(v*beta)) / beta)
	}, promoteToFloat(input.DType()))
}

// GELU returns the Gaussian error linear unit
func GELU(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		return tensor.NewScalarFloat(0.5 * v * (1.0 + math.Erf(v/math.Sqrt2)))
	}, promoteToFloat(input.DType()))
}

// Silu returns x * sigmoid(x) (Swish activation)
func Silu(input *tensor.Tensor) *tensor.Tensor {
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		v := s.Float64()
		return tensor.NewScalarFloat(v / (1.0 + math.Exp(-v)))
	}, promoteToFloat(input.DType()))
}

// Complex-specific operations

// Real returns the real part of a complex tensor
func Real(input *tensor.Tensor) *tensor.Tensor {
	if !input.DType().IsComplex() {
		return input.Clone()
	}

	outDType := input.DType().ToReal()
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(real(s.Complex128()))
	}, outDType)
}

// Imag returns the imaginary part of a complex tensor
func Imag(input *tensor.Tensor) *tensor.Tensor {
	if !input.DType().IsComplex() {
		return tensor.Zeros(input.Shape(), input.DType().ToReal())
	}

	outDType := input.DType().ToReal()
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarFloat(imag(s.Complex128()))
	}, outDType)
}

// Conj returns the complex conjugate
func Conj(input *tensor.Tensor) *tensor.Tensor {
	if !input.DType().IsComplex() {
		return input.Clone()
	}

	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		return tensor.NewScalarComplex(cmplx.Conj(s.Complex128()))
	}, input.DType())
}

// Angle returns the phase angle of complex numbers
func Angle(input *tensor.Tensor) *tensor.Tensor {
	outDType := input.DType().ToReal()
	return applyUnary(input, func(s tensor.Scalar) tensor.Scalar {
		if s.IsComplex() {
			return tensor.NewScalarFloat(cmplx.Phase(s.Complex128()))
		}
		v := s.Float64()
		if v >= 0 {
			return tensor.NewScalarFloat(0)
		}
		return tensor.NewScalarFloat(math.Pi)
	}, outDType)
}

// Helper functions

// promoteToFloat ensures output is at least float for transcendental functions
func promoteToFloat(dtype tensor.DType) tensor.DType {
	if dtype.IsFloating() || dtype.IsComplex() {
		return dtype
	}
	return tensor.Float64
}
