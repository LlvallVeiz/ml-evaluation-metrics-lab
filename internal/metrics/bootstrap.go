package metrics

import (
	"fmt"
	"math"
	"sort"
)

// splitmix64 is a small deterministic PRNG (Stafford / Vigna). A
// hand-rolled generator keeps bootstrap results identical across Go
// versions and platforms for a given seed, which math/rand does not
// guarantee.
type splitmix64 struct{ state uint64 }

func (s *splitmix64) next() uint64 {
	s.state += 0x9E3779B97F4A7C15
	z := s.state
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// intn returns a value in [0, n). Modulo bias is negligible here
// (n is a dataset size, far below 2^64).
func (s *splitmix64) intn(n int) int {
	return int(s.next() % uint64(n))
}

// ConfidenceInterval is a percentile bootstrap interval.
type ConfidenceInterval struct {
	Estimate   float64 `json:"estimate"`
	Lower      float64 `json:"lower"`
	Upper      float64 `json:"upper"`
	Iterations int     `json:"iterations"`
	Used       int     `json:"used"`    // resamples that produced a value
	Skipped    int     `json:"skipped"` // resamples missing a class (AUC only)
	Seed       uint64  `json:"seed"`
}

// bootstrap runs the resampling loop. stat evaluates the metric on a
// resampled index set and reports false when the resample cannot
// produce a value (e.g. an AUC resample containing one class only).
func bootstrap(n, iterations int, seed uint64, alpha float64, estimate float64,
	stat func(idx []int) (float64, bool)) (ConfidenceInterval, error) {
	if iterations < 10 {
		return ConfidenceInterval{}, fmt.Errorf("metrics: bootstrap iterations must be >= 10, got %d", iterations)
	}
	if alpha <= 0 || alpha >= 1 {
		return ConfidenceInterval{}, fmt.Errorf("metrics: alpha must be in (0,1), got %v", alpha)
	}
	rng := &splitmix64{state: seed}
	estimates := make([]float64, 0, iterations)
	idx := make([]int, n)
	for b := 0; b < iterations; b++ {
		for i := range idx {
			idx[i] = rng.intn(n)
		}
		if v, ok := stat(idx); ok {
			estimates = append(estimates, v)
		}
	}
	if len(estimates) == 0 {
		return ConfidenceInterval{}, fmt.Errorf("metrics: every bootstrap resample was degenerate")
	}
	sort.Float64s(estimates)
	m := len(estimates)
	lo := int(math.Floor((alpha / 2) * float64(m)))
	hi := int(math.Ceil((1-alpha/2)*float64(m))) - 1
	if lo < 0 {
		lo = 0
	}
	if hi >= m {
		hi = m - 1
	}
	return ConfidenceInterval{
		Estimate:   estimate,
		Lower:      estimates[lo],
		Upper:      estimates[hi],
		Iterations: iterations,
		Used:       m,
		Skipped:    iterations - m,
		Seed:       seed,
	}, nil
}

// BootstrapAUC returns a percentile bootstrap CI for ROC AUC.
// Resamples containing a single class are skipped and counted.
func BootstrapAUC(y []int, scores []float64, iterations int, seed uint64, alpha float64) (ConfidenceInterval, error) {
	estimate, err := AUCRank(y, scores)
	if err != nil {
		return ConfidenceInterval{}, err
	}
	return bootstrap(len(y), iterations, seed, alpha, estimate, func(idx []int) (float64, bool) {
		ry := make([]int, len(idx))
		rs := make([]float64, len(idx))
		for i, j := range idx {
			ry[i], rs[i] = y[j], scores[j]
		}
		v, err := AUCRank(ry, rs)
		return v, err == nil
	})
}

// BootstrapF1 returns a percentile bootstrap CI for the F1 score of
// predicted labels against true labels (positive class = 1).
func BootstrapF1(yTrue, yPred []int, iterations int, seed uint64, alpha float64) (ConfidenceInterval, error) {
	full, err := Binary(yTrue, yPred, 1)
	if err != nil {
		return ConfidenceInterval{}, err
	}
	return bootstrap(len(yTrue), iterations, seed, alpha, full.F1, func(idx []int) (float64, bool) {
		rt := make([]int, len(idx))
		rp := make([]int, len(idx))
		for i, j := range idx {
			rt[i], rp[i] = yTrue[j], yPred[j]
		}
		m, err := Binary(rt, rp, 1)
		return m.F1, err == nil
	})
}
