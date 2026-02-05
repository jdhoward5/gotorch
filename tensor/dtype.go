package tensor

import (
	"fmt"
	"unsafe"
)

// DType represents the data type of tensor elements.

// TODO: Proper BFloat16 etc. support, for now implement as uint16 with conversion functions. Add later.

type DType uint8

const (
	Uint8 DType = iota
	Int8
	Int16
	Int32
	Int64
	Float16
	Float32
	Float64
	Complex64
	Complex128
	Bool
	BFloat16
	Undefined DType = 255
)

type dtypeInfo struct {
	size      uintptr // bytes per element
	name      string
	goName    string // for error messages
	isFloat   bool
	isComplex bool
	isSigned  bool
	isInt     bool
}

var dtypeTable = [256]dtypeInfo{
	Uint8:      {1, "uint8", "uint8", false, false, false, true},
	Int8:       {1, "int8", "int8", false, false, true, true},
	Int16:      {2, "int16", "int16", false, false, true, true},
	Int32:      {4, "int32", "int32", false, false, true, true},
	Int64:      {8, "int64", "int64", false, false, true, true},
	Float16:    {2, "float16", "float16", true, false, true, false},
	Float32:    {4, "float32", "float32", true, false, true, false},
	Float64:    {8, "float64", "float64", true, false, true, false},
	Complex64:  {8, "complex64", "complex64", true, true, true, false},
	Complex128: {16, "complex128", "complex128", true, true, true, false},
	Bool:       {1, "bool", "bool", false, false, false, false},
	BFloat16:   {2, "bfloat16", "bfloat16", true, false, true, false},
}

// Essential methods/info per Dtype added here

func (d DType) Size() uintptr {
	return dtypeTable[d].size
}

func (d DType) String() string {
	if info := dtypeTable[d]; info.name != "" {
		return info.name
	}
	return fmt.Sprintf("DType(%d)", uint8(d))
}

func (d DType) IsFloating() bool { return dtypeTable[d].isFloat }
func (d DType) IsComplex() bool  { return dtypeTable[d].isComplex }
func (d DType) IsSigned() bool   { return dtypeTable[d].isSigned }
func (d DType) IsIntegral() bool { return dtypeTable[d].isInt }
func (d DType) IsBool() bool     { return d == Bool }

// ToReal returns the real component type for commplex, or self
func (d DType) ToReal() DType {
	switch d {
	case Complex64:
		return Float32
	case Complex128:
		return Float64
	default:
		return d
	}
}

// ToComplex returns the complex version of a float type
func (d DType) ToComplex() DType {
	switch d {
	case Float32, BFloat16:
		return Complex64
	case Float64:
		return Complex128
	default:
		return d
	}
}

// CanCast checks if casting from -> to is allowed
func CanCast(from, to DType) bool {
	// Complex -> non-complex: disallowed
	if from.IsComplex() && !to.IsComplex() {
		return false
	}
	// Float -> integral: disallowed
	if from.IsFloating() && to.IsIntegral() {
		return false
	}
	// Non-bool -> bool: disallowed
	if from != Bool && to == Bool {
		return false
	}
	return true
}

// PromoteTypes returns the resulting dtype when operating on two tensors
// this implements PyTorch type promotion rules
func PromoteTypes(a, b DType) DType {
	if a == b {
		return a
	}

	// Category order: bool < int < float < complex
	// Within category: promote to larger size

	// Handle complex
	if a.IsComplex() || b.IsComplex() {
		baseA := complexBaseType(a)
		baseB := complexBaseType(b)

		promotedBase := promoteFloatTypes(baseA, baseB)

		return promotedBase.ToComplex()
	}

	// Handle float
	if a.IsFloating() || b.IsFloating() {
		// Promote to float, pick larger
		return promoteFloatTypes(toFloatDType(a), toFloatDType(b))
	}

	// Both integral (including bool)
	return promoteIntTypes(a, b)
}

// complexBaseType returns the underlying real type for a complex dtype
func complexBaseType(d DType) DType {
	switch d {
	case Complex64:
		return Float32
	case Complex128:
		return Float64
	default:
		return toFloatDType(d)
	}
}

// toFloatDType converts any dtype to its float equivalent
func toFloatDType(d DType) DType {
	if d.IsFloating() {
		return d
	}
	// Integers and bool promote to float64 for safety
	return Float64
}

// promoteFloatTypes promotes two float types
func promoteFloatTypes(a, b DType) DType {
	// Larger wins
	if dtypeTable[a].size >= dtypeTable[b].size {
		return a
	}
	return b
}

// promoteIntTypes promotes two integer types
func promoteIntTypes(a, b DType) DType {
	if a == Bool {
		return b
	}
	if b == Bool {
		return a
	}

	sizeA := dtypeTable[a].size
	sizeB := dtypeTable[b].size

	if sizeA > sizeB {
		return a
	}
	if sizeB > sizeA {
		return b
	}

	if a.IsSigned() {
		return a
	}
	return b
}

// UNSAFE SECTION
// Read/Write helpers for storage operations

// ReadFloat64 reads any numeric dtype as float64
func ReadFloat64(ptr unsafe.Pointer, d DType) float64 {
	switch d {
	case Float32:
		return float64(*(*float32)(ptr))
	case Float64:
		return *(*float64)(ptr)
	case Int32:
		return float64(*(*int32)(ptr))
	case Int64:
		return float64(*(*int64)(ptr))
	case Int16:
		return float64(*(*int16)(ptr))
	case Int8:
		return float64(*(*int8)(ptr))
	case Uint8:
		return float64(*(*uint8)(ptr))
	case Bool:
		if *(*bool)(ptr) {
			return 1.0
		}
		return 0.0
	default:
		panic(fmt.Sprintf("ReadFloat64: unsupported dtype %s", d))
	}
}

// WriteFloat64 writes a float64 value to storage at the given dtype
func WriteFloat64(ptr unsafe.Pointer, d DType, val float64) {
	switch d {
	case Float32:
		*(*float32)(ptr) = float32(val)
	case Float64:
		*(*float64)(ptr) = val
	case Int32:
		*(*int32)(ptr) = int32(val)
	case Int64:
		*(*int64)(ptr) = int64(val)
	case Int16:
		*(*int16)(ptr) = int16(val)
	case Int8:
		*(*int8)(ptr) = int8(val)
	case Uint8:
		*(*uint8)(ptr) = uint8(val)
	case Bool:
		*(*bool)(ptr) = val != 0
	default:
		panic(fmt.Sprintf("WriteFloat64: unsupported dtype %s", d))
	}
}

// ReadComplex64 reads a complex64 from memory
func ReadComplex64(ptr unsafe.Pointer) complex64 {
	return *(*complex64)(ptr)
}

// WriteComplex64 writes a complex64 to memory
func WriteComplex64(ptr unsafe.Pointer, val complex64) {
	*(*complex64)(ptr) = val
}

// ReadComplex128 reads a complex128 from memory
func ReadComplex128(ptr unsafe.Pointer) complex128 {
	return *(*complex128)(ptr)
}

// WriteComplex128 writes a complex128 to memory
func WriteComplex128(ptr unsafe.Pointer, val complex128) {
	*(*complex128)(ptr) = val
}

// ReadComplex reads any complex dtype as a complex128 (upcasting if needed)
func ReadComplex(ptr unsafe.Pointer, d DType) complex128 {
	switch d {
	case Complex64:
		c := *(*complex64)(ptr)
		return complex128(c)
	case Complex128:
		return *(*complex128)(ptr)
	default:
		// For non-complex types, return as a real part only
		return complex(ReadFloat64(ptr, d), 0)
	}
}

// WriteComplex writes a complex128 value, converting it to the target dtype
func WriteComplex(ptr unsafe.Pointer, d DType, val complex128) {
	switch d {
	case Complex64:
		*(*complex64)(ptr) = complex64(val)
	case Complex128:
		*(*complex128)(ptr) = val
	default:
		// For non-complex types, write only the real part
		WriteFloat64(ptr, d, real(val))
	}
}

// Enhanced generic read/write that handles complex

// Scalar represents any numeric value (real or complex)
type Scalar struct {
	floatVal   float64
	complexVal complex128
	isComplex  bool
}

// NewScalarFloat creates a scalar from a real number
func NewScalarFloat(v float64) Scalar {
	return Scalar{floatVal: v, isComplex: false}
}

// NewScalarComplex creates a scalar from a complex number
func NewScalarComplex(v complex128) Scalar {
	return Scalar{complexVal: v, isComplex: true}
}

// IsComplex returns true if this scalar is complex
func (s Scalar) IsComplex() bool {
	return s.isComplex
}

// Float64 returns the scalar as float64 (real part if complex)
func (s Scalar) Float64() float64 {
	if s.isComplex {
		return real(s.complexVal)
	}
	return s.floatVal
}

// Complex128 returns the scalar as complex128
func (s Scalar) Complex128() complex128 {
	if s.isComplex {
		return s.complexVal
	}
	return complex(s.floatVal, 0)
}

// String returns a string representation
func (s Scalar) String() string {
	if s.isComplex {
		return fmt.Sprintf("(%g%+gj)", real(s.complexVal), imag(s.complexVal))
	}
	return fmt.Sprintf("%g", s.floatVal)
}

// ReadScalar reads any dtype and returns as Scalar
func ReadScalar(ptr unsafe.Pointer, d DType) Scalar {
	if d.IsComplex() {
		return NewScalarComplex(ReadComplex(ptr, d))
	}
	return NewScalarFloat(ReadFloat64(ptr, d))
}

// WriteScalar writes a Scalar to memory in the given dtype
func WriteScalar(ptr unsafe.Pointer, d DType, s Scalar) {
	if d.IsComplex() {
		WriteComplex(ptr, d, s.Complex128())
	} else {
		WriteFloat64(ptr, d, s.Float64())
	}
}

// Complex-aware Type Promotion

// ResultDType returns the appropriate result dtype for an operation
// involving the given DTypes (handles complex promotion)
func ResultDType(dtypes ...DType) DType {
	if len(dtypes) == 0 {
		return Float32
	}
	result := dtypes[0]
	for _, d := range dtypes[1:] {
		result = PromoteTypes(result, d)
	}
	return result
}
