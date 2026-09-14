package main

import (
	"fmt"

	. "github.com/acid33/stats-models"
)

func main() {

	//X = [1., 2., 3., 4., 5.]
	//y = [2.1, 3.9, 6.2, 8., 10.1]

	data := [][]float64{
		{1, 2.1},
		{2, 3.9},
		{3, 6.2},
		{4, 8},
		{5, 10.1},
	}

	rls := NewRLS(1, 1000)

	var w1, w0 float64
	for _, d := range data {
		X, y := d[0], d[1]
		w1, w0 = rls.Fit(X, y)
	}

	fmt.Println(w1, w0)
}
