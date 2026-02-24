package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
)

func loadCSV(path string) ([]float64, []float64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	r := csv.NewReader(f)
	r.ReuseRecord = true // reuse record slice per row — avoids per-row allocation

	// skip header
	if _, err = r.Read(); err != nil {
		return nil, nil, err
	}

	x := make([]float64, 0, 10_000)
	y := make([]float64, 0, 10_000)
	for {
		row, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, nil, err
		}
		xi, err := strconv.ParseFloat(row[0], 64)
		if err != nil {
			return nil, nil, fmt.Errorf("x parse: %w", err)
		}
		yi, err := strconv.ParseFloat(row[1], 64)
		if err != nil {
			return nil, nil, fmt.Errorf("y parse: %w", err)
		}
		x = append(x, xi)
		y = append(y, yi)
	}
	return x, y, nil
}

func gradientDescentFromData(x, y []float64, alpha float64, maxIter int) (float64, float64) {
	w, b := 0.0, 0.0

	for i := range maxIter {
		dj_dw, dj_db := computeGradient(x, y, w, b)
		w -= alpha * dj_dw
		b -= alpha * dj_db

		if (i+1)%1000 == 0 {
			cost := computeCost(x, y, w, b)
			fmt.Printf("iter %6d  cost=%.4f  w=%.6f  b=%.6f\n", i+1, cost, w, b)
		}
	}

	return w, b
}

func main() {
	filePath := flag.String("file", "", "Path to CSV dataset")
	flag.Parse()

	if *filePath == "" {
		fmt.Fprintln(os.Stderr, "usage: go run . --file <dataset.csv>")
		os.Exit(1)
	}

	x, y, err := loadCSV(*filePath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error loading CSV: %v\n", err)
		os.Exit(1)
	}
	fmt.Printf("Loaded %d samples from %s\n", len(x), *filePath)

	w, b := gradientDescentFromData(x, y, 1e-4, 10_000)

	finalCost := computeCost(x, y, w, b)
	fmt.Printf("\nFinal: w=%.6f  b=%.6f  cost=%.4f\n", w, b, finalCost)
}
