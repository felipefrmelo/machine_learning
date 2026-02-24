package main

import (
	"math"
	"os"
	"strconv"
	"testing"
)

var benchmarkCostSink float64

func benchmarkIntFromEnv(key string, defaultValue int) int {
	value := os.Getenv(key)
	if value == "" {
		return defaultValue
	}

	parsed, err := strconv.Atoi(value)
	if err != nil || parsed <= 0 {
		return defaultValue
	}

	return parsed
}

func buildBenchmarkDataset(size int) ([]float64, []float64) {
	x := make([]float64, size)
	y := make([]float64, size)

	for i := range x {
		xi := float64(i%1000) * 0.5
		x[i] = xi
		y[i] = 2.5*xi + 7.0
	}

	return x, y
}

func Test_computeConst(t *testing.T) {
	tests := []struct {
		name string // description of this test case
		x    []float64
		y    []float64
		w    float64
		b    float64
		cost float64
	}{
		{
			name: "Test case 1",
			x:    []float64{1.0, 2.0},
			y:    []float64{300.0, 500.0},
			w:    200.0,
			b:    100.0,
			cost: 0.0,
		},

		{
			name: "Test case 2",
			x:    []float64{1.0, 2.0},
			y:    []float64{300.0, 500.0},
			w:    150.0,
			b:    50.0,
			cost: 8125.0,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {

			result := computeCost(tt.x, tt.y, tt.w, tt.b)

			if result != tt.cost {
				t.Errorf("computeConst() = %v, want %v", result, tt.cost)
			}

		})
	}
}

func BenchmarkComputeConst(b *testing.B) {
	size := benchmarkIntFromEnv("GD_BENCH_SIZE", 10000)
	x, y := buildBenchmarkDataset(size)

	w := 2.5
	bias := 7.0

	b.ReportAllocs()

	for b.Loop() {
		benchmarkCostSink = computeCost(x, y, w, bias)
	}
}

func Test_computeGradientDescent(t *testing.T) {
	tests := []struct {
		name string // description of this test case
		x    []float64
		y    []float64
		w    float64
		b    float64
	}{
		{
			name: "Test case 1",
			x:    []float64{1.0, 2.0},
			y:    []float64{300.0, 500.0},
			w:    200.0,
			b:    100.0,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, got2 := computeGradientDescent(tt.x, tt.y)

			const tolerance = 0.01
			if math.Abs(got-tt.w) > tolerance {
				t.Errorf("computeGradientDescent() w = %v, want %v (±%v)", got, tt.w, tolerance)
			}

			if math.Abs(got2-tt.b) > tolerance {
				t.Errorf("computeGradientDescent() b = %v, want %v (±%v)", got2, tt.b, tolerance)
			}

		})
	}
}
