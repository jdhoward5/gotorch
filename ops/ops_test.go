package ops

import (
	"math"
	"testing"

	"github.com/jdhoward5/gotorch/tensor"
)

func TestBroadcast(t *testing.T) {
	tests := []struct {
		a, b     []int
		expected []int
		ok       bool
	}{
		{[]int{3}, []int{3}, []int{3}, true},
		{[]int{1}, []int{3}, []int{3}, true},
		{[]int{3, 1}, []int{1, 4}, []int{3, 4}, true},
		{[]int{2, 3}, []int{3}, []int{2, 3}, true},
		{[]int{5, 1, 4}, []int{3, 1}, []int{5, 3, 4}, true},
		{[]int{3}, []int{4}, nil, false},
	}

	for _, tt := range tests {
		result, err := BroadcastShapes(tt.a, tt.b)
		if tt.ok {
			if err != nil {
				t.Errorf("BroadcastShapes(%v, %v) error: %v", tt.a, tt.b, err)
				continue
			}
			if !sliceEqual(result, tt.expected) {
				t.Errorf("BroadcastShapes(%v, %v) = %v, want %v", tt.a, tt.b, result, tt.expected)
			}
		} else {
			if err == nil {
				t.Errorf("BroadcastShapes(%v, %v) should fail", tt.a, tt.b)
			}
		}
	}
}

func TestAdd(t *testing.T) {
	a := tensor.FromSliceFloat64([]float64{1, 2, 3})
	b := tensor.FromSliceFloat64([]float64{4, 5, 6})

	c, err := Add(a, b)
	if err != nil {
		t.Fatal(err)
	}

	expected := []float64{5, 7, 9}
	for i, exp := range expected {
		if c.GetFloat([]int{i}) != exp {
			t.Errorf("Add[%d] = %v, want %v", i, c.GetFloat([]int{i}), exp)
		}
	}
}

func TestAddBroadcast(t *testing.T) {
	a := tensor.FromSliceFloat64([]float64{1, 2, 3}).View([]int{3, 1})
	b := tensor.FromSliceFloat64([]float64{10, 20})

	c, err := Add(a, b)
	if err != nil {
		t.Fatal(err)
	}

	if c.Size(0) != 3 || c.Size(1) != 2 {
		t.Errorf("shape = %v, want [3, 2]", c.Shape())
	}

	// Expected: [[11, 21], [12, 22], [13, 23]]
	if c.GetFloat([]int{0, 0}) != 11 || c.GetFloat([]int{2, 1}) != 23 {
		t.Error("broadcast add values incorrect")
	}
}

func TestUnaryOps(t *testing.T) {
	x := tensor.FromSliceFloat64([]float64{1, 4, 9, 16})

	// Sqrt
	sqrtX := Sqrt(x)
	if sqrtX.GetFloat([]int{1}) != 2.0 {
		t.Errorf("sqrt(4) = %v, want 2", sqrtX.GetFloat([]int{1}))
	}

	// Exp
	expX := Exp(tensor.FromSliceFloat64([]float64{0, 1}))
	if math.Abs(expX.GetFloat([]int{0})-1.0) > 1e-10 {
		t.Errorf("exp(0) = %v, want 1", expX.GetFloat([]int{0}))
	}

	// Neg
	negX := Neg(x)
	if negX.GetFloat([]int{0}) != -1.0 {
		t.Errorf("neg(1) = %v, want -1", negX.GetFloat([]int{0}))
	}
}

func TestSum(t *testing.T) {
	x := tensor.FromSliceFloat64([]float64{1, 2, 3, 4, 5, 6}).View([]int{2, 3})

	// Total sum
	total := Sum(x)
	if total.Float64() != 21 {
		t.Errorf("sum = %v, want 21", total.Float64())
	}

	// Sum along dim 0
	sum0 := SumDim(x, 0, false)
	if sum0.Size(0) != 3 {
		t.Errorf("sum dim 0 shape = %v, want [3]", sum0.Shape())
	}
	// [1+4, 2+5, 3+6] = [5, 7, 9]
	if sum0.GetFloat([]int{0}) != 5 {
		t.Errorf("sum dim 0 [0] = %v, want 5", sum0.GetFloat([]int{0}))
	}

	// Sum along dim 1
	sum1 := SumDim(x, 1, false)
	// [1+2+3, 4+5+6] = [6, 15]
	if sum1.GetFloat([]int{0}) != 6 || sum1.GetFloat([]int{1}) != 15 {
		t.Errorf("sum dim 1 = %v, want [6, 15]", sum1)
	}
}

func TestMean(t *testing.T) {
	x := tensor.FromSliceFloat64([]float64{1, 2, 3, 4})

	mean := Mean(x)
	if mean.Float64() != 2.5 {
		t.Errorf("mean = %v, want 2.5", mean.Float64())
	}
}

func TestMaxMin(t *testing.T) {
	x := tensor.FromSliceFloat64([]float64{3, 1, 4, 1, 5, 9, 2, 6})

	if Max(x).Float64() != 9 {
		t.Errorf("max = %v, want 9", Max(x))
	}
	if Min(x).Float64() != 1 {
		t.Errorf("min = %v, want 1", Min(x))
	}
	if Argmax(x) != 5 {
		t.Errorf("argmax = %v, want 5", Argmax(x))
	}
}

func TestMatmul(t *testing.T) {
	// 2x3 @ 3x2 = 2x2
	a := tensor.FromSliceFloat64([]float64{1, 2, 3, 4, 5, 6}).View([]int{2, 3})
	b := tensor.FromSliceFloat64([]float64{7, 8, 9, 10, 11, 12}).View([]int{3, 2})

	c, err := Matmul(a, b)
	if err != nil {
		t.Fatal(err)
	}

	if c.Size(0) != 2 || c.Size(1) != 2 {
		t.Errorf("shape = %v, want [2, 2]", c.Shape())
	}

	// c[0,0] = 1*7 + 2*9 + 3*11 = 7 + 18 + 33 = 58
	if c.GetFloat([]int{0, 0}) != 58 {
		t.Errorf("c[0,0] = %v, want 58", c.GetFloat([]int{0, 0}))
	}
}

func TestDot(t *testing.T) {
	a := tensor.FromSliceFloat64([]float64{1, 2, 3})
	b := tensor.FromSliceFloat64([]float64{4, 5, 6})

	result, err := Dot(a, b)
	if err != nil {
		t.Fatal(err)
	}

	// 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
	if result.Item().Float64() != 32 {
		t.Errorf("dot = %v, want 32", result.Item())
	}
}

func TestWhere(t *testing.T) {
	cond := tensor.FromSliceFloat64([]float64{1, 0, 1, 0})
	x := tensor.FromSliceFloat64([]float64{1, 2, 3, 4})
	y := tensor.FromSliceFloat64([]float64{10, 20, 30, 40})

	result, err := Where(cond, x, y)
	if err != nil {
		t.Fatal(err)
	}

	expected := []float64{1, 20, 3, 40}
	for i, exp := range expected {
		if result.GetFloat([]int{i}) != exp {
			t.Errorf("where[%d] = %v, want %v", i, result.GetFloat([]int{i}), exp)
		}
	}
}

func TestCompare(t *testing.T) {
	a := tensor.FromSliceFloat64([]float64{1, 2, 3})
	b := tensor.FromSliceFloat64([]float64{2, 2, 2})

	lt, _ := Lt(a, b)
	if lt.GetFloat([]int{0}) != 1 || lt.GetFloat([]int{1}) != 0 || lt.GetFloat([]int{2}) != 0 {
		t.Errorf("lt = %v, want [1, 0, 0]", lt)
	}

	eq, _ := Eq(a, b)
	if eq.GetFloat([]int{1}) != 1 {
		t.Errorf("eq[1] = %v, want 1", eq.GetFloat([]int{1}))
	}
}

func TestActivations(t *testing.T) {
	x := tensor.FromSliceFloat64([]float64{-2, -1, 0, 1, 2})

	// ReLU
	relu := Relu(x)
	expected := []float64{0, 0, 0, 1, 2}
	for i, exp := range expected {
		if relu.GetFloat([]int{i}) != exp {
			t.Errorf("relu[%d] = %v, want %v", i, relu.GetFloat([]int{i}), exp)
		}
	}

	// Sigmoid at 0 should be 0.5
	sig := Sigmoid(tensor.FromSliceFloat64([]float64{0}))
	if math.Abs(sig.GetFloat([]int{0})-0.5) > 1e-10 {
		t.Errorf("sigmoid(0) = %v, want 0.5", sig.GetFloat([]int{0}))
	}
}

func sliceEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
