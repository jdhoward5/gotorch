package tensor

import (
	"fmt"
	"sync/atomic"
	"unsafe"
)

// Storage is a reference-counted contiguous memory buffer
// Multiple tensors can share the same storage (views)
// Storage is dtype-agnostic - it only knows about bytes
type Storage struct {
	impl *storageImpl
}

// storageImpl is the actual storage data, shared via reference counting
type storageImpl struct {
	data     []byte // Raw memory buffer
	refcount int64  // Atomic reference count
	device   Device // CPU, CUDA, etc.
	pinned   bool   // Pinned memory (for CUDA transfers)
}

// Device represents where the storage lives
type Device uint8

const (
	CPU Device = iota
	CUDA
	// Add more as needed
)

func (d Device) String() string {
	switch d {
	case CPU:
		return "cpu"
	case CUDA:
		return "cuda"
	default:
		return fmt.Sprintf("device(%d)", d)
	}
}

// Storage constructors

// NewStorage allocates a new storage with the given size in bytes
func NewStorage(nbytes int) *Storage {
	return NewStorageOnDevice(nbytes, CPU)
}

// NewStorageOnDevice allocates storage on a specific device
func NewStorageOnDevice(nbytes int, device Device) *Storage {
	impl := &storageImpl{
		data:     make([]byte, nbytes),
		refcount: 1,
		device:   device,
	}
	return &Storage{impl: impl}
}

// NewStorageFromBytes creates storage from existing bytes (takes ownership)
func NewStorageFromBytes(data []byte) *Storage {
	impl := &storageImpl{
		data:     data,
		refcount: 1,
		device:   CPU,
	}
	return &Storage{impl: impl}
}

// NewStorageWithElements allocates storage for n elements of given dtype
func NewStorageWithElements(n int, dtype DType) *Storage {
	nbytes := n * int(dtype.Size())
	return NewStorage(nbytes)
}

// Reference Counting

// Retain increments the reference count
func (s *Storage) Retain() *Storage {
	if s.impl != nil {
		atomic.AddInt64(&s.impl.refcount, 1)
	}
	return s
}

// Release decrements the reference count
// When count hits zero, the storage is eligible for garbage collection
func (s *Storage) Release() {
	if s.impl != nil {
		if atomic.AddInt64(&s.impl.refcount, -1) == 0 {
			// Go GC will handle cleanup... in CUDA, you'd call free() here
			s.impl.data = nil
		}
	}
}

// RefCount returns current reference count (for debugging)
func (s *Storage) RefCount() int64 {
	if s.impl == nil {
		return 0
	}
	return atomic.LoadInt64(&s.impl.refcount)
}

// Clone creates a deep copy with refcount = 1
func (s *Storage) Clone() *Storage {
	if s.impl == nil {
		return &Storage{}
	}
	newData := make([]byte, len(s.impl.data))
	copy(newData, s.impl.data)
	return &Storage{
		impl: &storageImpl{
			data:     newData,
			refcount: 1,
			device:   s.impl.device,
		},
	}
}

// Basic accessors

// Len returns the size in bytes
func (s *Storage) Len() int {
	if s.impl == nil {
		return 0
	}
	return len(s.impl.data)
}

// Device returns the device this storage lives on
func (s *Storage) Device() Device {
	if s.impl == nil {
		return CPU
	}
	return s.impl.device
}

// Data returns the raw byte slice (!! dangerous !!)
func (s *Storage) Data() []byte {
	if s.impl == nil {
		return nil
	}
	return s.impl.data
}

// DataPtr returns an unsafe pointer to the start of data
func (s *Storage) DataPtr() unsafe.Pointer {
	if s.impl == nil || len(s.impl.data) == 0 {
		return nil
	}
	return unsafe.Pointer(&s.impl.data[0])
}

// PtrAt returns an unsafe pointer at byte offset
func (s *Storage) PtrAt(byteOffset int) unsafe.Pointer {
	if s.impl == nil || byteOffset >= len(s.impl.data) {
		return nil
	}
	return unsafe.Pointer(&s.impl.data[byteOffset])
}

// Typed Read/Write operations
// Workhorses for the tensor element access

// GetFloat32 reads a float32 at the given byte offset
func (s *Storage) GetFloat32(byteOffset int) float32 {
	return *(*float32)(unsafe.Pointer(&s.impl.data[byteOffset]))
}

// SetFloat32 writes a float32 at the given byte offset
func (s *Storage) SetFloat32(byteOffset int, val float32) {
	*(*float32)(unsafe.Pointer(&s.impl.data[byteOffset])) = val
}

// GetFloat64 reads a float64 at the given byte offset
func (s *Storage) GetFloat64(byteOffset int) float64 {
	return *(*float64)(unsafe.Pointer(&s.impl.data[byteOffset]))
}

// SetFloat64 writes a float64 at the given byte offset
func (s *Storage) SetFloat64(byteOffset int, val float64) {
	*(*float64)(unsafe.Pointer(&s.impl.data[byteOffset])) = val
}

// GetInt32 reads an int32 at the given byte offset
func (s *Storage) GetInt32(byteOffset int) int32 {
	return *(*int32)(unsafe.Pointer(&s.impl.data[byteOffset]))
}

// SetInt32 writes an int32 at the given byte offset
func (s *Storage) SetInt32(byteOffset int, val int32) {
	*(*int32)(unsafe.Pointer(&s.impl.data[byteOffset])) = val
}

// GetInt64 reads an int64 at the given byte offset
func (s *Storage) GetInt64(byteOffset int) int64 {
	return *(*int64)(unsafe.Pointer(&s.impl.data[byteOffset]))
}

// SetInt64 writes an int64 at the given byte offset
func (s *Storage) SetInt64(byteOffset int, val int64) {
	*(*int64)(unsafe.Pointer(&s.impl.data[byteOffset])) = val
}

// GetBool reads a bool at the given byte offset
func (s *Storage) GetBool(byteOffset int) bool {
	return s.impl.data[byteOffset] != 0
}

// SetBool writes a bool at the given byte offset
func (s *Storage) SetBool(byteOffset int, val bool) {
	if val {
		s.impl.data[byteOffset] = 1
	} else {
		s.impl.data[byteOffset] = 0
	}
}

// Generic DType-aware accessors

// Get reads an element as float64 (for generic operations)
func (s *Storage) Get(byteOffset int, dtype DType) float64 {
	ptr := unsafe.Pointer(&s.impl.data[byteOffset])
	return ReadFloat64(ptr, dtype)
}

// Set writes a float64 value converted to the storage dtype
func (s *Storage) Set(byteOffset int, dtype DType, val float64) {
	ptr := unsafe.Pointer(&s.impl.data[byteOffset])
	WriteFloat64(ptr, dtype, val) // from dtype.go
}

// Bulk Operations

// Zero sets all bytes to 0
func (s *Storage) Zero() {
	for i := range s.impl.data {
		s.impl.data[i] = 0
	}
}

// CopyFrom copies data from another storage
func (s *Storage) CopyFrom(src *Storage) {
	copy(s.impl.data, src.impl.data)
}

// Resize changes the storage size (may reallocate)
// Note: PyTorch storages can be resizable or not
func (s *Storage) Resize(newSize int) {
	if newSize == len(s.impl.data) {
		return
	}
	newData := make([]byte, newSize)
	copy(newData, s.impl.data)
	s.impl.data = newData
}

// Slice operations

// Slice returns a new Storage that shares the underlying data
func (s *Storage) Slice(start, end int) *Storage {
	// Increment the ref count
	s.Retain()
	// Create a new storage pointing to the same impl
	// Note: the slice view is handled at the Tensor level via offset/strides
	return s
}

// Note: True slicing that creates a smaller storage view is tricky
// because Go slices already have this capability. For tensor views,
// we typically keep the full storage and adjust offset in the Tensor.

// Complex Number accessors

// GetComplex64 reads a complex64 at the given byte offset
func (s *Storage) GetComplex64(byteOffset int) complex64 {
	return *(*complex64)(unsafe.Pointer(&s.impl.data[byteOffset]))
}

// SetComplex64 writes a complex64 at the given byte offset
func (s *Storage) SetComplex64(byteOffset int, val complex64) {
	*(*complex64)(unsafe.Pointer(&s.impl.data[byteOffset])) = val
}

// GetComplex128 reads a complex128 at the given byte offset
func (s *Storage) GetComplex128(byteOffset int) complex128 {
	return *(*complex128)(unsafe.Pointer(&s.impl.data[byteOffset]))
}

// SetComplex128 writes a complex128 at the given byte offset
func (s *Storage) SetComplex128(byteOffset int, val complex128) {
	*(*complex128)(unsafe.Pointer(&s.impl.data[byteOffset])) = val
}

// GetComplex reads a complex value as complex128 (generic)
func (s *Storage) GetComplex(byteOffset int, dtype DType) complex128 {
	ptr := unsafe.Pointer(&s.impl.data[byteOffset])
	return ReadComplex(ptr, dtype)
}

// SetComplex writes a complex128 value converted to the storage dtype
func (s *Storage) SetComplex(byteOffset int, dtype DType, val complex128) {
	ptr := unsafe.Pointer(&s.impl.data[byteOffset])
	WriteComplex(ptr, dtype, val)
}

// Scalar-based generic accessors (handles both real and complex)

// GetScalar reads any element as a scalar
func (s *Storage) GetScalar(byteOffset int, dtype DType) Scalar {
	ptr := unsafe.Pointer(&s.impl.data[byteOffset])
	return ReadScalar(ptr, dtype)
}

// SetScalar writes a scalar value
func (s *Storage) SetScalar(byteOffset int, dtype DType, val Scalar) {
	ptr := unsafe.Pointer(&s.impl.data[byteOffset])
	WriteScalar(ptr, dtype, val)
}

// Complex-aware bulk operations

// FillComplex64 fills storage with a complex64 value
func (s *Storage) FillComplex64(val complex64) {
	elemSize := 8 // complex64 is 8 bytes
	for offset := 0; offset+elemSize <= len(s.impl.data); offset += elemSize {
		s.SetComplex64(offset, val)
	}
}

// FillComplex128 fills storage with a complex128 value
func (s *Storage) FillComplex128(val complex128) {
	elemSize := 16 // complex128 is 16 bytes
	for offset := 0; offset+elemSize <= len(s.impl.data); offset += elemSize {
		s.SetComplex128(offset, val)
	}
}

// FillScalar fills storage with a scalar value (real or complex)
func (s *Storage) FillScalar(dtype DType, val Scalar) {
	elemSize := int(dtype.Size())
	for offset := 0; offset+elemSize <= len(s.impl.data); offset += elemSize {
		s.SetScalar(offset, dtype, val)
	}
}
