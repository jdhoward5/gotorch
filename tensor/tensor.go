package tensor

import (
	"fmt"
	"strings"
	"unsafe"
)

// Tensor is a multi-dimensional array with shared storage
// Multiple tensors can be views of the same underlying data
type Tensor struct {
	storage       *Storage // Shared, reference-counted storage
	storageOffset int      // Element offset into storage (not bytes)
	shape         []int    // Dimensions, e.g. [2, 3, 4]
	strides       []int    // Elements to skip per dimension
	numel         int      // Total number of elements (cached)
	dtype         DType    // Element data type

	// Autograd fields (TODO)
	requiresGrad bool
	grad         *Tensor
	gradFn       any // Will be GradFunction later
}

// Constructors

// NewTensor creates a new tensor with the given shape and dtype.
// Data is zeroed
func NewTensor(shape []int, dtype DType) *Tensor {
	numel := computeNumel(shape)
	storage := NewStorageWithElements(numel, dtype)
	strides := computeContiguousStrides(shape)

	return &Tensor{
		storage:       storage,
		storageOffset: 0,
		shape:         copyIntSlice(shape),
		strides:       strides,
		numel:         numel,
		dtype:         dtype,
	}
}

// NewTensorWithStorage creates a tensor using existing storage
// This is the low-level constructor for creating views
func NewTensorWithStorage(storage *Storage, offset int, shape, strides []int, dtype DType) *Tensor {
	storage.Retain() // Increment refcount
	return &Tensor{
		storage:       storage,
		storageOffset: offset,
		shape:         copyIntSlice(shape),
		strides:       copyIntSlice(strides),
		numel:         computeNumel(shape),
		dtype:         dtype,
	}
}

// Zeros creates a tensor filled with zeros
func Zeros(shape []int, dtype DType) *Tensor {
	t := NewTensor(shape, dtype)
	// Go make() zeroes by default
	return t
}

// Ones creates a tensor filled with ones
func Ones(shape []int, dtype DType) *Tensor {
	t := NewTensor(shape, dtype)
	one := NewScalarFloat(1.0)
	t.Fill(one)
	return t
}

// Full creates a tensor filled with a scalar value
func Full(shape []int, val Scalar, dtype DType) *Tensor {
	t := NewTensor(shape, dtype)
	t.Fill(val)
	return t
}

// Empty creates an uninitialized tensor (may contain garbage)
func Empty(shape []int, dtype DType) *Tensor {
	return NewTensor(shape, dtype)
}

// Scalar creates a 0-dimensional tensor containing a single value
func ScalarTensor(val Scalar, dtype DType) *Tensor {
	t := NewTensor([]int{}, dtype)
	t.SetItem([]int{}, val)
	return t
}

// FromSliceFloat32 creates a 1D tensor from a Go slice
func FromSliceFloat32(data []float32) *Tensor {
	t := NewTensor([]int{len(data)}, Float32)
	for i, v := range data {
		t.storage.SetFloat32(i*4, v)
	}
	return t
}

// FromSliceFloat64 creates a 1D tensor from a Go slice
func FromSliceFloat64(data []float64) *Tensor {
	t := NewTensor([]int{len(data)}, Float64)
	for i, v := range data {
		t.storage.SetFloat64(i*8, v)
	}
	return t
}

// FromSliceInt64 creates a 1D tensor from a Go slice
func FromSliceInt64(data []int64) *Tensor {
	t := NewTensor([]int{len(data)}, Int64)
	for i, v := range data {
		t.storage.SetInt64(i*8, v)
	}
	return t
}

// FromSliceComplex128 creates a 1D tensor from a Go slice
func FromSliceComplex128(data []complex128) *Tensor {
	t := NewTensor([]int{len(data)}, Complex128)
	for i, v := range data {
		t.storage.SetComplex128(i*16, v)
	}
	return t
}

// Basic properties

// Shape returns the tensor dimensions
func (t *Tensor) Shape() []int {
	return copyIntSlice(t.shape)
}

// Strides returns the stride for each dimension (in elements)
func (t *Tensor) Strides() []int {
	return copyIntSlice(t.strides)
}

// Dim returns the number of dimensions
func (t *Tensor) Dim() int {
	return len(t.shape)
}

// Size returns the size of a specific dimension
func (t *Tensor) Size(dim int) int {
	dim = t.normalizeDim(dim)
	return t.shape[dim]
}

// Numel returns the total number of elements
func (t *Tensor) Numel() int {
	return t.numel
}

// DType returns the data type
func (t *Tensor) DType() DType {
	return t.dtype
}

// Device returns the device (CPU, CUDA, etc.)
func (t *Tensor) Device() Device {
	return t.storage.Device()
}

// Storage returns the underlying storage
func (t *Tensor) Storage() *Storage {
	return t.storage
}

// StorageOffset returns the element offset into storage
func (t *Tensor) StorageOffset() int {
	return t.storageOffset
}

// IsContiguous returns true of the tensor is contiguous in memory
func (t *Tensor) IsContiguous() bool {
	if t.numel <= 1 {
		return true
	}

	expectedStride := 1
	for i := len(t.shape) - 1; i >= 0; i-- {
		if t.shape[i] != 1 && t.strides[i] != expectedStride {
			return false
		}
		expectedStride *= t.shape[i]
	}
	return true
}

// IsScalar returns true if this is a 0-dimensional tensor
func (t *Tensor) IsScalar() bool {
	return len(t.shape) == 0
}

// Element access

// byteOffset computes the byte offset for a given element index
func (t *Tensor) byteOffset(indices []int) int {
	if len(indices) != len(t.shape) {
		panic(fmt.Sprintf("index dimension mismatch: got %d, want %d", len(indices), len(t.shape)))
	}

	elemOffset := t.storageOffset
	for i, idx := range indices {
		if idx < 0 || idx >= t.shape[i] {
			panic(fmt.Sprintf("index %d is out of bounds for dimension %d with size %d", idx, i, t.shape[i]))
		}
		elemOffset += idx * t.strides[i]
	}
	return elemOffset * int(t.dtype.Size())
}

// flatByteOffset computes the byte offset for a flat index (for contiguous tensors)
func (t *Tensor) flatByteOffset(flatIdx int) int {
	return (t.storageOffset + flatIdx) * int(t.dtype.Size())
}

// GetItem returns the element at the given indices as a Scalar
func (t *Tensor) GetItem(indices []int) Scalar {
	offset := t.byteOffset(indices)
	return t.storage.GetScalar(offset, t.dtype)
}

// SetItem sets the element at the given indices
func (t *Tensor) SetItem(indices []int, val Scalar) {
	offset := t.byteOffset(indices)
	t.storage.SetScalar(offset, t.dtype, val)
}

// Item returns the value of a scalar (0-dim) tensor
func (t *Tensor) Item() Scalar {
	if t.numel != 1 {
		panic(fmt.Sprintf("Item() requires exactly 1 element, got %d", t.numel))
	}
	if len(t.shape) == 0 {
		return t.GetItem([]int{})
	}
	// For 1-element tensors with shape like [1] or [1,1]
	indices := make([]int, len(t.shape))
	return t.GetItem(indices)
}

// GetFloat returns the element as a float64 (convenience method)
func (t *Tensor) GetFloat(indices []int) float64 {
	return t.GetItem(indices).Float64()
}

// SetFloat sets elment from float64 (convenience method)
func (t *Tensor) SetFloat(indices []int, val float64) {
	t.SetItem(indices, NewScalarFloat(val))
}

// DataPtr returns an unsafe pointer to the first element
func (t *Tensor) DataPtr() unsafe.Pointer {
	byteOffset := t.storageOffset * int(t.dtype.Size())
	return t.storage.PtrAt(byteOffset)
}

// Iteration helpers

// ForEach calls fn for each element with its flat index and indices
func (t *Tensor) ForEach(fn func(flatIdx int, indices []int, val Scalar)) {
	indices := make([]int, len(t.shape))
	for flatIdx := 0; flatIdx < t.numel; flatIdx++ {
		val := t.GetItem(indices)
		fn(flatIdx, indices, val)

		// Increment indices (row-major order)
		for dim := len(t.shape) - 1; dim >= 0; dim-- {
			indices[dim]++
			if indices[dim] < t.shape[dim] {
				break
			}
			indices[dim] = 0
		}
	}
}

// ForEachContiguous iterates efficiently over contiguous tensors
func (t *Tensor) ForEachContiguous(fn func(flatIdx int, val Scalar)) {
	if !t.IsContiguous() {
		panic("ForEachContiguous called on non-contigouous tensor")
	}

	elemSize := int(t.dtype.Size())
	for i := 0; i < t.numel; i++ {
		offset := t.flatByteOffset(i)
		val := t.storage.GetScalar(offset, t.dtype)
		fn(i, val)
	}
	_ = elemSize // silence unused
}

// Fill operations

// Fill fills the tensor with a scalar value
func (t *Tensor) Fill(val Scalar) {
	t.ForEach(func(flatIdx int, indices []int, _ Scalar) {
		t.SetItem(indices, val)
	})
}

// Zero_ fills the tensor with zeros (in-place)
func (t *Tensor) Zero_() *Tensor {
	t.Fill(NewScalarFloat(0))
	return t
}

// Fill_ fills the tensor with a value (in-place)
func (t *Tensor) Fill_(val Scalar) *Tensor {
	t.Fill(val)
	return t
}

// View operations (no data copy)

// View returns a new tensor with a different shape but same data
func (t *Tensor) View(newShape []int) *Tensor {
	if !t.IsContiguous() {
		panic("View requires a contiguous tensor. Call Contiguous() first.")
	}

	// Handle -1 in shape (infer dimension)
	newShape = t.inferShape(newShape)

	newNumel := computeNumel(newShape)
	if newNumel != t.numel {
		panic(fmt.Sprintf("cannot view tensor of %d elements as shape %v (%d elements)",
			t.numel, newShape, newNumel))
	}

	return NewTensorWithStorage(
		t.storage,
		t.storageOffset,
		newShape,
		computeContiguousStrides(newShape),
		t.dtype,
	)
}

// Reshape returns a view if possible, otherwise copies
func (t *Tensor) Reshape(newShape []int) *Tensor {
	if t.IsContiguous() {
		return t.View(newShape)
	}
	return t.Contiguous().View(newShape)
}

// Flatten returns a 1D view of the tensor
func (t *Tensor) Flatten() *Tensor {
	return t.Reshape([]int{t.numel})
}

// Squeeze removes dimensions of size 1
func (t *Tensor) Squeeze() *Tensor {
	newShape := make([]int, 0, len(t.shape))
	newStrides := make([]int, 0, len(t.strides))

	for i, s := range t.shape {
		if s != 1 {
			newShape = append(newShape, s)
			newStrides = append(newStrides, t.strides[i])
		}
	}

	if len(newShape) == 0 {
		// All dimensions were 1, result is scalar
		newShape = []int{}
		newStrides = []int{}
	}

	return NewTensorWithStorage(t.storage, t.storageOffset, newShape, newStrides, t.dtype)
}

// SqueezeDim removes dimension dim if it has size 1
func (t *Tensor) SqueezeDim(dim int) *Tensor {
	dim = t.normalizeDim(dim)
	if t.shape[dim] != 1 {
		return t
	}

	newShape := make([]int, 0, len(t.shape)-1)
	newStrides := make([]int, 0, len(t.strides)-1)

	for i := range t.shape {
		if i != dim {
			newShape = append(newShape, t.shape[i])
			newStrides = append(newStrides, t.strides[i])
		}
	}

	return NewTensorWithStorage(t.storage, t.storageOffset, newShape, newStrides, t.dtype)
}

// Unsqueeze adds a dimension of size 1 at the given position
func (t *Tensor) Unsqueeze(dim int) *Tensor {
	// Allow dim to be in range [0, ndim]
	if dim < 0 {
		dim = len(t.shape) + dim + 1
	}
	if dim < 0 || dim > len(t.shape) {
		panic(fmt.Sprintf("dimension out of range: %d", dim))
	}

	newShape := make([]int, len(t.shape)+1)
	newStrides := make([]int, len(t.strides)+1)

	copy(newShape[:dim], t.shape[:dim])
	copy(newStrides[:dim], t.strides[:dim])

	newShape[dim] = 1
	// Stride for size-1 dimension doesn't matter, but convention is
	// to make it equal to the next stride (or 1 if last)
	if dim < len(t.strides) {
		newStrides[dim] = t.strides[dim]
	} else if len(t.strides) > 0 {
		newStrides[dim] = 1
	} else {
		newStrides[dim] = 1
	}

	copy(newShape[dim+1:], t.shape[dim:])
	copy(newStrides[dim+1:], t.strides[dim:])

	return NewTensorWithStorage(t.storage, t.storageOffset, newShape, newStrides, t.dtype)
}

// T returns transpose for 2D tensors (swaps dimensions)
func (t *Tensor) T() *Tensor {
	if len(t.shape) != 2 {
		panic("T() requires a 2D tensor")
	}
	return t.Transpose(0, 1)
}

// Transpose swaps two dimensions
func (t *Tensor) Transpose(dim0, dim1 int) *Tensor {
	dim0 = t.normalizeDim(dim0)
	dim1 = t.normalizeDim(dim1)

	newShape := copyIntSlice(t.shape)
	newStrides := copyIntSlice(t.strides)

	newShape[dim0], newShape[dim1] = newShape[dim1], newShape[dim0]
	newStrides[dim0], newStrides[dim1] = newStrides[dim1], newStrides[dim0]

	return NewTensorWithStorage(t.storage, t.storageOffset, newShape, newStrides, t.dtype)
}

// Permute rearranges dimensions according to the given order
func (t *Tensor) Permute(dims []int) *Tensor {
	if len(dims) != len(t.shape) {
		panic("Permute: number of dimensions must match")
	}

	// Validate dims is a permutation
	seen := make([]bool, len(dims))
	for _, d := range dims {
		d = t.normalizeDim(d)
		if seen[d] {
			panic("Permute: repeated dimension")
		}
		seen[d] = true
	}

	newShape := make([]int, len(t.shape))
	newStrides := make([]int, len(t.strides))

	for i, d := range dims {
		d = t.normalizeDim(d)
		newShape[i] = t.shape[d]
		newStrides[i] = t.strides[d]
	}

	return NewTensorWithStorage(t.storage, t.storageOffset, newShape, newStrides, t.dtype)
}

// Contiguous returns a contiguous copy if needed, or self if already contiguous
func (t *Tensor) Contiguous() *Tensor {
	if t.IsContiguous() {
		return t
	}
	return t.Clone()
}

// Slicing operations

// Slice returns a view of a slice along dimension 0
// similar to tensor[start:end] in Python
func (t *Tensor) Slice(dim, start, end int) *Tensor {
	dim = t.normalizeDim(dim)

	// Handle negative indices
	if start < 0 {
		start = t.shape[dim] + start
	}
	if end < 0 {
		end = t.shape[dim] + end
	}

	// Clamp to valid range
	if start < 0 {
		start = 0
	}
	if end > t.shape[dim] {
		end = t.shape[dim]
	}
	if start > end {
		start = end
	}

	newShape := copyIntSlice(t.shape)
	newShape[dim] = end - start

	newOffset := t.storageOffset + start*t.strides[dim]

	return NewTensorWithStorage(t.storage, newOffset, newShape, t.strides, t.dtype)
}

// Select returns a view with one dimension removed (indexing)
// Similar to tensor[idx] along a dimension
func (t *Tensor) Select(dim, index int) *Tensor {
	dim = t.normalizeDim(dim)

	if index < 0 {
		index = t.shape[dim] + index
	}
	if index < 0 || index >= t.shape[dim] {
		panic(fmt.Sprintf("index %d out of bounds for dimension %d", index, dim))
	}

	newShape := make([]int, len(t.shape)-1)
	newStrides := make([]int, len(t.strides)-1)

	copy(newShape[:dim], t.shape[:dim])
	copy(newShape[dim:], t.shape[dim+1:])
	copy(newStrides[:dim], t.strides[:dim])
	copy(newStrides[dim:], t.strides[dim+1:])

	newOffset := t.storageOffset + index*t.strides[dim]

	return NewTensorWithStorage(t.storage, newOffset, newShape, newStrides, t.dtype)
}

// Narrow returns a narrowed view along a dimension
func (t *Tensor) Narrow(dim, start, length int) *Tensor {
	return t.Slice(dim, start, start+length)
}

// Copy operations

// Clone creates a deep copy of the tensor
func (t *Tensor) Clone() *Tensor {
	result := NewTensor(t.shape, t.dtype)

	// Copy element by element (handles non-contiguous)
	t.ForEach(func(flatIdx int, indices []int, val Scalar) {
		result.SetItem(indices, val)
	})

	return result
}

// CopyFrom copies data from another tensor
func (t *Tensor) CopyFrom(src *Tensor) {
	if t.numel != src.numel {
		panic("CopyFrom: size mismatch")
	}

	// Element by element copy
	srcIndices := make([]int, len(src.shape))
	dstIndices := make([]int, len(t.shape))

	for i := 0; i < t.numel; i++ {
		val := src.GetItem(srcIndices)
		t.SetItem(dstIndices, val)

		// Increment source indices
		for dim := len(src.shape) - 1; dim >= 0; dim-- {
			srcIndices[dim]++
			if srcIndices[dim] < src.shape[dim] {
				break
			}
			srcIndices[dim] = 0
		}

		// Increment dest indices
		for dim := len(t.shape) - 1; dim >= 0; dim-- {
			dstIndices[dim]++
			if dstIndices[dim] < t.shape[dim] {
				break
			}
			dstIndices[dim] = 0
		}
	}
}

// To converts tensor to a different dtype
func (t *Tensor) To(dtype DType) *Tensor {
	if t.dtype == dtype {
		return t
	}

	result := NewTensor(t.shape, dtype)
	t.ForEach(func(flatIdx int, indices []int, val Scalar) {
		result.SetItem(indices, val)
	})
	return result
}

// Expand and broadcast (no copy, use stride tricks)

// Expand broadcasts tensor to a larger shape
// Dimensions of size 1 can be expanded to larger sizes
func (t *Tensor) Expand(newShape []int) *Tensor {
	if len(newShape) < len(t.shape) {
		panic("Expand: new shape must have at least as many dimensions")
	}

	// Pad shape on the left with 1s
	ndiff := len(newShape) - len(t.shape)
	oldShape := make([]int, len(newShape))
	oldStrides := make([]int, len(newShape))

	for i := 0; i < ndiff; i++ {
		oldShape[i] = 1
		oldStrides[i] = 0
	}
	copy(oldShape[ndiff:], t.shape)
	copy(oldStrides[ndiff:], t.strides)

	// Compute new strides
	expandedStrides := make([]int, len(newShape))
	for i := range newShape {
		switch oldShape[i] {
		case newShape[i]:
			expandedStrides[i] = oldStrides[i]
		case 1:
			expandedStrides[i] = 0 // Broadcast: stride of 0 repeats the data
		default:
			panic(fmt.Sprintf("Expand: cannot expand dimension %d from %d to %d",
				i, oldShape[i], newShape[i]))
		}
	}

	return NewTensorWithStorage(t.storage, t.storageOffset, newShape, expandedStrides, t.dtype)
}

// String representation
func (t *Tensor) String() string {
	var sb strings.Builder

	sb.WriteString("tensor(")
	t.writeData(&sb, 0, make([]int, len(t.shape)), 0)
	sb.WriteString(fmt.Sprintf(", dtype=%s)", t.dtype))

	return sb.String()
}

func (t *Tensor) writeData(sb *strings.Builder, dim int, indices []int, depth int) {
	if len(t.shape) == 0 {
		// Scalar
		val := t.GetItem([]int{})
		sb.WriteString(val.String())
		return
	}

	if dim == len(t.shape) {
		val := t.GetItem(indices)
		sb.WriteString(val.String())
		return
	}

	sb.WriteString("[")
	for i := 0; i < t.shape[dim]; i++ {
		if i > 0 {
			sb.WriteString(", ")
			if dim < len(t.shape)-1 {
				sb.WriteString("\n")
				sb.WriteString(strings.Repeat(" ", depth+8))
			}
		}
		indices[dim] = i
		t.writeData(sb, dim+1, indices, depth+1)
	}
	sb.WriteString("]")
}

// GoString implements fmt.GoStringer for %#v
func (t *Tensor) GoString() string {
	return fmt.Sprintf("Tensor{shape=%v, strides=%v, dtype=%s, offset=%d, numel=%d}",
		t.shape, t.strides, t.dtype, t.storageOffset, t.numel)
}

// Cleanup

// Release releases the tensor's reference to storage
func (t *Tensor) Release() {
	if t.storage != nil {
		t.storage.Release()
		t.storage = nil
	}
}

// Helper functions

// normalizeDim converts negative dimension to positive
func (t *Tensor) normalizeDim(dim int) int {
	if dim < 0 {
		dim = len(t.shape) + dim
	}
	if dim < 0 || dim >= len(t.shape) {
		panic(fmt.Sprintf("dimension %d out of range for tensor with %d dimensions", dim, len(t.shape)))
	}
	return dim
}

// inferShape replaces -1 with the inferred shape
func (t *Tensor) inferShape(shape []int) []int {
	result := copyIntSlice(shape)
	unknownIdx := -1
	known := 1

	for i, s := range result {
		if s == -1 {
			if unknownIdx != -1 {
				panic("can only specify one unknown dimension (-1)")
			}
			unknownIdx = i
		} else if s < 0 {
			panic(fmt.Sprintf("invalid shape dimension: %d", s))
		} else {
			known *= s
		}
	}

	if unknownIdx != -1 {
		if t.numel%known != 0 {
			panic(fmt.Sprintf("cannot reshape tensor of %d elements to %v", t.numel, shape))
		}
		result[unknownIdx] = t.numel / known
	}

	return result
}

// computeNumel calculates total elements from shape
func computeNumel(shape []int) int {
	if len(shape) == 0 {
		return 1 // Scalar
	}
	n := 1
	for _, s := range shape {
		n *= s
	}
	return n
}

// computeContiguousStrides returns row-major (C-order) strides
func computeContiguousStrides(shape []int) []int {
	if len(shape) == 0 {
		return []int{}
	}

	strides := make([]int, len(shape))
	stride := 1
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

// copyIntSlice creates a copy of an int slice
func copyIntSlice(s []int) []int {
	if s == nil {
		return nil
	}
	result := make([]int, len(s))
	copy(result, s)
	return result
}
