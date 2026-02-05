package tensor

import (
	"math"
	"math/cmplx"
)

// Complex number construction helpers

// Complex creates a complex128 from real and imaginary parts
func Complex(real, imag float64) complex128 {
	return complex(real, imag)
}

// Complex64 creates a complex64 from real and imaginary parts
func Complex64From(real, imag float32) complex64 {
	return complex(real, imag)
}

// Polar creates a complex number from polar coordinates (r, theta)
func Polar(r, theta float64) complex128 {
	return cmplx.Rect(r, theta)
}

// Complex operations that mirror PyTorch

// Real returns the real part of a complex number
func Real(c complex128) float64 {
	return real(c)
}

// Imag returns the imaginary part of a complex number
func Imag(c complex128) float64 {
	return imag(c)
}

// Abs returns the absolute value (magnitude) of a complex number
func Abs(c complex128) float64 {
	return cmplx.Abs(c)
}

// Angle returns the phase angle (argument) in radians
func Angle(c complex128) float64 {
	return cmplx.Phase(c)
}

// Conj returns the complex conjugate
func Conj(c complex128) complex128 {
	return cmplx.Conj(c)
}

// Complex math functions

// Exp returns e**c
func ComplexExp(c complex128) complex128 {
	return cmplx.Exp(c)
}

// Log returns the natural logarithm
func ComplexLog(c complex128) complex128 {
	return cmplx.Log(c)
}

// Sqrt returns the square root
func ComplexSqrt(c complex128) complex128 {
	return cmplx.Sqrt(c)
}

// Pow returns x**y
func ComplexPow(x, y complex128) complex128 {
	return cmplx.Pow(x, y)
}

// Sin returns the sine
func ComplexSin(c complex128) complex128 {
	return cmplx.Sin(c)
}

// Cos returns the cosine
func ComplexCos(c complex128) complex128 {
	return cmplx.Cos(c)
}

// Tan returns the tangent
func ComplexTan(c complex128) complex128 {
	return cmplx.Tan(c)
}

// Sinh returns the hyperbolic sine
func ComplexSinh(c complex128) complex128 {
	return cmplx.Sinh(c)
}

// Cosh returns the hyperbolic cosine
func ComplexCosh(c complex128) complex128 {
	return cmplx.Cosh(c)
}

// Tanh returns the hyperbolic tangent
func ComplexTanh(c complex128) complex128 {
	return cmplx.Tanh(c)
}

// Complex Number Predicates

// IsNaN returns true if either part is NaN
func ComplexIsNaN(c complex128) bool {
	return cmplx.IsNaN(c)
}

// IsInf returns true if either part is infinite
func ComplexIsInf(c complex128) bool {
	return cmplx.IsInf(c)
}

// Scalar arithmetic operations
// These handle real/complex operations

// ScalarAdd adds two scalars
func ScalarAdd(a, b Scalar) Scalar {
	if a.IsComplex() || b.IsComplex() {
		return NewScalarComplex(a.Complex128() + b.Complex128())
	}
	return NewScalarFloat(a.Float64() + b.Float64())
}

// ScalarSub subtracts two scalars
func ScalarSub(a, b Scalar) Scalar {
	if a.IsComplex() || b.IsComplex() {
		return NewScalarComplex(a.Complex128() - b.Complex128())
	}
	return NewScalarFloat(a.Float64() - b.Float64())
}

// ScalarMul multiplies two scalars
func ScalarMul(a, b Scalar) Scalar {
	if a.IsComplex() || b.IsComplex() {
		return NewScalarComplex(a.Complex128() * b.Complex128())
	}
	return NewScalarFloat(a.Float64() * b.Float64())
}

// ScalarDiv divides two scalars
func ScalarDiv(a, b Scalar) Scalar {
	if a.IsComplex() || b.IsComplex() {
		return NewScalarComplex(a.Complex128() / b.Complex128())
	}
	return NewScalarFloat(a.Float64() / b.Float64())
}

// ScalarNeg negates a scalar
func ScalarNeg(a Scalar) Scalar {
	if a.IsComplex() {
		return NewScalarComplex(-a.Complex128())
	}
	return NewScalarFloat(-a.Float64())
}

// ScalarAbs returns the absolute value
func ScalarAbs(a Scalar) Scalar {
	if a.IsComplex() {
		// Abs of a complex returns real
		return NewScalarFloat(Abs(a.Complex128()))
	}
	return NewScalarFloat(math.Abs(a.Float64()))
}

// ScalarConj returns the complex conjugate (identity for reals)
func ScalarConj(a Scalar) Scalar {
	if a.IsComplex() {
		return NewScalarComplex(Conj(a.Complex128()))
	}
	return a
}

// ScalarEqual checks if two scalars are equal
func ScalarEqual(a, b Scalar) bool {
	if a.IsComplex() || b.IsComplex() {
		return a.Complex128() == b.Complex128()
	}
	return a.Float64() == b.Float64()
}

// ScalarClose checks if two scalars are approximately equal
func ScalarClose(a, b Scalar, rtol, atol float64) bool {
	if a.IsComplex() || b.IsComplex() {
		diff := Abs(a.Complex128() - b.Complex128())
		return diff <= atol+rtol*Abs(b.Complex128())
	}
	diff := math.Abs(a.Float64() - b.Float64())
	return diff <= atol+rtol*math.Abs(b.Float64())
}
