package tensor

import (
	"testing"
	"unsafe"
)

func TestComplexMemoryLayout(t *testing.T) {
	// Verify complex64 is 8 bytes: [float32 real][float32 imag]
	if unsafe.Sizeof(complex64(0)) != 8 {
		t.Errorf("complex64 should be 8 bytes, got %d", unsafe.Sizeof(complex64(0)))
	}

	// Verify complex128 is 16 bytes: [float64 real][float64 imag]
	if unsafe.Sizeof(complex128(0)) != 16 {
		t.Errorf("complex128 should be 16 bytes, got %d", unsafe.Sizeof(complex128(0)))
	}

	// Verify we can read real/imag parts via pointer arithmetic
	c64 := complex(float32(1.5), float32(2.5))
	ptr := unsafe.Pointer(&c64)
	realPart := *(*float32)(ptr)
	imagPart := *(*float32)(unsafe.Add(ptr, 4))

	if realPart != 1.5 {
		t.Errorf("Expected real=1.5, got %f", realPart)
	}
	if imagPart != 2.5 {
		t.Errorf("Expected imag=2.5, got %f", imagPart)
	}

	// Same for complex128
	c128 := complex(float64(3.5), float64(4.5))
	ptr128 := unsafe.Pointer(&c128)
	realPart64 := *(*float64)(ptr128)
	imagPart64 := *(*float64)(unsafe.Add(ptr128, 8))

	if realPart64 != 3.5 {
		t.Errorf("Expected real=3.5, got %f", realPart64)
	}
	if imagPart64 != 4.5 {
		t.Errorf("Expected imag=4.5, got %f", imagPart64)
	}
}

func TestStorageComplex(t *testing.T) {
	// Allocate storage for 4 complex64 values
	s := NewStorageWithElements(4, Complex64)

	// Write some values
	s.SetComplex64(0, complex(1, 2))
	s.SetComplex64(8, complex(3, 4))
	s.SetComplex64(16, complex(5, 6))
	s.SetComplex64(24, complex(7, 8))

	// Read them back
	if s.GetComplex64(0) != complex(float32(1), float32(2)) {
		t.Errorf("Mismatch at offset 0")
	}
	if s.GetComplex64(16) != complex(float32(5), float32(6)) {
		t.Errorf("Mismatch at offset 16")
	}

	// Test generic accessor
	c := s.GetComplex(8, Complex64)
	if real(c) != 3 || imag(c) != 4 {
		t.Errorf("Generic GetComplex failed: got %v", c)
	}
}

func TestScalarPromotion(t *testing.T) {
	// Real + Real = Real
	a := NewScalarFloat(2.0)
	b := NewScalarFloat(3.0)
	c := ScalarAdd(a, b)
	if c.IsComplex() || c.Float64() != 5.0 {
		t.Errorf("Real+Real failed: %v", c)
	}

	// Real + Complex = Complex
	d := NewScalarComplex(complex(1, 2))
	e := ScalarAdd(a, d)
	if !e.IsComplex() {
		t.Errorf("Real+Complex should be complex")
	}
	expected := complex(3.0, 2.0) // 2 + (1+2i)
	if e.Complex128() != expected {
		t.Errorf("Expected %v, got %v", expected, e.Complex128())
	}
}

func TestDTypePromotion(t *testing.T) {
	tests := []struct {
		a, b     DType
		expected DType
	}{
		{Float32, Float32, Float32},
		{Float32, Float64, Float64},
		{Int32, Float32, Float32},
		{Float32, Complex64, Complex64},
		{Float64, Complex64, Complex128}, // Float64 promotes Complex64 to Complex128
		{Complex64, Complex128, Complex128},
		{Int64, Complex64, Complex64},
	}

	for _, tt := range tests {
		result := PromoteTypes(tt.a, tt.b)
		if result != tt.expected {
			t.Errorf("PromoteTypes(%s, %s) = %s, want %s",
				tt.a, tt.b, result, tt.expected)
		}
	}
}

func TestTensorCreation(t *testing.T) {
	// Basic creation
	x := NewTensor([]int{2, 3}, Float32)
	if x.Dim() != 2 {
		t.Errorf("expected dim 2, got %d", x.Dim())
	}
	if x.Numel() != 6 {
		t.Errorf("expected numel 6, got %d", x.Numel())
	}
	if !x.IsContiguous() {
		t.Error("new tensor should be contiguous")
	}

	// Check strides are row-major
	strides := x.Strides()
	if strides[0] != 3 || strides[1] != 1 {
		t.Errorf("expected strides [3, 1], got %v", strides)
	}
}

func TestTensorScalar(t *testing.T) {
	// 0-dimensional tensor
	x := ScalarTensor(NewScalarFloat(42.0), Float64)
	if !x.IsScalar() {
		t.Error("should be scalar")
	}
	if x.Numel() != 1 {
		t.Errorf("scalar should have numel 1, got %d", x.Numel())
	}
	if x.Item().Float64() != 42.0 {
		t.Errorf("expected 42.0, got %v", x.Item())
	}
}

func TestTensorElementAccess(t *testing.T) {
	x := NewTensor([]int{2, 3}, Float64)

	// Set values
	x.SetFloat([]int{0, 0}, 1.0)
	x.SetFloat([]int{0, 1}, 2.0)
	x.SetFloat([]int{0, 2}, 3.0)
	x.SetFloat([]int{1, 0}, 4.0)
	x.SetFloat([]int{1, 1}, 5.0)
	x.SetFloat([]int{1, 2}, 6.0)

	// Read values
	if x.GetFloat([]int{0, 0}) != 1.0 {
		t.Error("element [0,0] mismatch")
	}
	if x.GetFloat([]int{1, 2}) != 6.0 {
		t.Error("element [1,2] mismatch")
	}
}

func TestTensorView(t *testing.T) {
	x := FromSliceFloat64([]float64{1, 2, 3, 4, 5, 6})

	// Reshape to 2x3
	y := x.View([]int{2, 3})
	if y.Size(0) != 2 || y.Size(1) != 3 {
		t.Errorf("expected shape [2, 3], got %v", y.Shape())
	}

	// Views share storage
	x.SetFloat([]int{0}, 100.0)
	if y.GetFloat([]int{0, 0}) != 100.0 {
		t.Error("view should share storage")
	}

	// Test -1 inference
	z := x.View([]int{-1, 2})
	if z.Size(0) != 3 || z.Size(1) != 2 {
		t.Errorf("expected shape [3, 2], got %v", z.Shape())
	}
}

func TestTensorTranspose(t *testing.T) {
	x := NewTensor([]int{2, 3}, Float64)
	for i := 0; i < 2; i++ {
		for j := 0; j < 3; j++ {
			x.SetFloat([]int{i, j}, float64(i*3+j))
		}
	}

	// Transpose
	y := x.T()

	// Check shape
	if y.Size(0) != 3 || y.Size(1) != 2 {
		t.Errorf("expected shape [3, 2], got %v", y.Shape())
	}

	// Check values
	if y.GetFloat([]int{0, 0}) != 0.0 {
		t.Error("transpose element [0,0] mismatch")
	}
	if y.GetFloat([]int{0, 1}) != 3.0 {
		t.Errorf("transpose element [0,1] expected 3.0, got %v", y.GetFloat([]int{0, 1}))
	}
	if y.GetFloat([]int{2, 1}) != 5.0 {
		t.Errorf("transpose element [2,1] expected 5.0, got %v", y.GetFloat([]int{2, 1}))
	}

	// Transposed tensor should NOT be contiguous
	if y.IsContiguous() {
		t.Error("transposed tensor should not be contiguous")
	}
}

func TestTensorSlice(t *testing.T) {
	x := FromSliceFloat64([]float64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9})
	y := x.View([]int{2, 5})

	// Slice first row
	row0 := y.Select(0, 0)
	if row0.Dim() != 1 || row0.Size(0) != 5 {
		t.Errorf("expected 1D tensor of size 5, got shape %v", row0.Shape())
	}
	if row0.GetFloat([]int{0}) != 0.0 || row0.GetFloat([]int{4}) != 4.0 {
		t.Error("select row 0 values mismatch")
	}

	// Slice range
	cols := y.Slice(1, 1, 4) // columns 1, 2, 3
	if cols.Size(0) != 2 || cols.Size(1) != 3 {
		t.Errorf("expected shape [2, 3], got %v", cols.Shape())
	}
}

func TestTensorExpand(t *testing.T) {
	// Create a [1, 3] tensor
	x := FromSliceFloat64([]float64{1, 2, 3}).View([]int{1, 3})

	// Expand to [4, 3]
	y := x.Expand([]int{4, 3})

	if y.Size(0) != 4 || y.Size(1) != 3 {
		t.Errorf("expected shape [4, 3], got %v", y.Shape())
	}

	// All rows should have same values (broadcasted)
	for i := 0; i < 4; i++ {
		for j := 0; j < 3; j++ {
			expected := float64(j + 1)
			if y.GetFloat([]int{i, j}) != expected {
				t.Errorf("expand [%d,%d] expected %v, got %v", i, j, expected, y.GetFloat([]int{i, j}))
			}
		}
	}

	// Expanded tensor uses stride 0 for broadcast dimension
	if y.Strides()[0] != 0 {
		t.Errorf("expected stride 0 for expanded dimension, got %d", y.Strides()[0])
	}
}

func TestTensorComplex(t *testing.T) {
	x := NewTensor([]int{2, 2}, Complex128)

	x.SetItem([]int{0, 0}, NewScalarComplex(complex(1, 2)))
	x.SetItem([]int{0, 1}, NewScalarComplex(complex(3, 4)))
	x.SetItem([]int{1, 0}, NewScalarComplex(complex(5, 6)))
	x.SetItem([]int{1, 1}, NewScalarComplex(complex(7, 8)))

	val := x.GetItem([]int{0, 1})
	if !val.IsComplex() {
		t.Error("should be complex")
	}
	if val.Complex128() != complex(3, 4) {
		t.Errorf("expected (3+4i), got %v", val.Complex128())
	}
}

func TestTensorClone(t *testing.T) {
	x := FromSliceFloat64([]float64{1, 2, 3, 4})
	y := x.Clone()

	// Modify original
	x.SetFloat([]int{0}, 100.0)

	// Clone should be independent
	if y.GetFloat([]int{0}) != 1.0 {
		t.Error("clone should be independent of original")
	}
}

func TestTensorContiguous(t *testing.T) {
	x := NewTensor([]int{3, 4}, Float64)
	for i := 0; i < 12; i++ {
		x.SetFloat([]int{i / 4, i % 4}, float64(i))
	}

	// Transpose makes it non-contiguous
	y := x.T()
	if y.IsContiguous() {
		t.Error("transposed should be non-contiguous")
	}

	// Contiguous() should return a copy
	z := y.Contiguous()
	if !z.IsContiguous() {
		t.Error("Contiguous() result should be contiguous")
	}

	// Values should match
	if z.GetFloat([]int{0, 1}) != y.GetFloat([]int{0, 1}) {
		t.Error("Contiguous() values mismatch")
	}
}

func TestTensorSqueeze(t *testing.T) {
	x := NewTensor([]int{1, 3, 1, 4, 1}, Float32)
	y := x.Squeeze()

	expectedShape := []int{3, 4}
	if len(y.Shape()) != len(expectedShape) {
		t.Errorf("expected shape %v, got %v", expectedShape, y.Shape())
	}
	for i, s := range expectedShape {
		if y.Shape()[i] != s {
			t.Errorf("expected shape %v, got %v", expectedShape, y.Shape())
			break
		}
	}
}

func TestTensorUnsqueeze(t *testing.T) {
	x := NewTensor([]int{3, 4}, Float32)

	y := x.Unsqueeze(0)
	if y.Dim() != 3 || y.Size(0) != 1 {
		t.Errorf("expected shape [1, 3, 4], got %v", y.Shape())
	}

	z := x.Unsqueeze(-1)
	if z.Dim() != 3 || z.Size(2) != 1 {
		t.Errorf("expected shape [3, 4, 1], got %v", z.Shape())
	}
}
