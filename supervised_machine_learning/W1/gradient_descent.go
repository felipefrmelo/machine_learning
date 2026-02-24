package main

import (
	"fmt"
)

func computeCost(x, y []float64, w, b float64) float64 {
	cost := 0.0
	for i, xi := range x {
		d := w*xi + b - y[i]
		cost += d * d
	}
	return cost / (2.0 * float64(len(x)))
}

func computeGradient(x, y []float64, w, b float64) (float64, float64) {

	ch := make(chan [2]float64, 4)

	m := len(x)
	x1, x2, x3, x4 := x[0:m/4], x[m/4:m/2], x[m/2:3*m/4], x[3*m/4:m]
	y1, y2, y3, y4 := y[0:m/4], y[m/4:m/2], y[m/2:3*m/4], y[3*m/4:m]

	go _computeGradient(x1, w, b, y1, ch)
	go _computeGradient(x2, w, b, y2, ch)
	go _computeGradient(x3, w, b, y3, ch)
	go _computeGradient(x4, w, b, y4, ch)

	wr1 := <-ch
	wr2 := <-ch
	wr3 := <-ch
	wr4 := <-ch

	return (wr1[0] + wr2[0] + wr3[0] + wr4[0]) / float64(m), (wr1[1] + wr2[1] + wr3[1] + wr4[1]) / float64(m)
}

func _computeGradient(x []float64, w float64, b float64, y []float64, ch chan [2]float64) {
	dj_dw := 0.0
	dj_db := 0.0
	for i, xi := range x {
		err := w*xi + b - y[i]
		dj_dw += err * xi
		dj_db += err
	}

	ch <- [2]float64{dj_dw, dj_db}
}

func computeGradientDescent(x, y []float64) (float64, float64) {

	w, b := 0., 0.0

	tol := 1e-6

	delta := 1e-2

	for range 100000 {

		dj_dw, dj_db := computeGradient(x, y, w, b)

		w = w - delta*dj_dw
		b = b - delta*dj_db

		cost := computeCost(x, y, w, b)
		if cost <= tol {
			fmt.Printf("w = %f , b = %f\n", w, b)
			fmt.Printf("cost = %f", cost)

			break
		}

	}

	return w, b
}
