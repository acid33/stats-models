package stats_models

import (
	"gonum.org/v1/gonum/mat"
)

func CalcLambda(points float64) float64 {
	return (points - 1) / points
}

type RLS struct {
	lambda float64
	delta  float64
	w      *mat.Dense
	p      *mat.Dense
}

func NewRLS(lambda float64, delta float64) *RLS {
	// Initialize weights
	w := mat.NewDense(2, 1, nil)

	// Initialize covariance matrix
	p := mat.NewDense(2, 2, []float64{delta, 0, 0, delta})

	return &RLS{
		lambda: lambda,
		delta:  delta,
		w:      w,
		p:      p,
	}
}

func (rls *RLS) Fit(X, y float64) (float64, float64) {
	Xk := mat.NewDense(2, 1, []float64{X, 1})
	yk := y

	// predict error calculation
	var matrix11 mat.Dense

	matrix11.Mul(Xk.T(), rls.w)
	priorError := yk - matrix11.At(0, 0)

	// coefficient Kalman gain
	var K mat.Dense
	K.Mul(rls.p, Xk)

	matrix11.Mul(Xk.T(), &K)
	matrix11.Apply(func(i, j int, v float64) float64 {
		return v + rls.lambda
	}, &matrix11)

	K.Scale(1/matrix11.At(0, 0), &K)

	// weights correction
	var weights mat.Dense
	weights.Scale(priorError, &K)
	rls.w.Add(rls.w, &weights)

	// update covariance matrix P
	var g mat.Dense
	g.Mul(Xk.T(), rls.p)

	var l mat.Dense
	l.Mul(&K, &g)
	rls.p.Sub(rls.p, &l)
	rls.p.Scale(1/rls.lambda, rls.p)

	return rls.Weights()
}

func (rls *RLS) Weights() (float64, float64) {
	return rls.w.At(0, 0), rls.w.At(1, 0)
}
