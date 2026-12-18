package metrics

import (
	"fmt"
	"sort"
)

// ThresholdResult describes one candidate decision threshold and the
// operating point it produces (predict positive when score >=
// Threshold).
type ThresholdResult struct {
	Threshold   float64 `json:"threshold"`
	YoudenJ     float64 `json:"youden_j"`
	F1          float64 `json:"f1"`
	Precision   float64 `json:"precision"`
	Recall      float64 `json:"recall"` // sensitivity
	Specificity float64 `json:"specificity"`
}

// evaluateThresholds returns the operating point for every distinct
// score, in ascending threshold order.
func evaluateThresholds(y []int, scores []float64) ([]ThresholdResult, error) {
	pos, neg, err := checkBinaryScores(y, scores)
	if err != nil {
		return nil, err
	}
	if pos == 0 || neg == 0 {
		return nil, fmt.Errorf("metrics: threshold selection needs both classes, got %d positive and %d negative", pos, neg)
	}
	thresholds := distinctThresholds(scores)
	sort.Float64s(thresholds)
	out := make([]ThresholdResult, 0, len(thresholds))
	for _, t := range thresholds {
		tp, fp := countsAt(y, scores, t)
		fn, tn := pos-tp, neg-fp
		m := MetricsFromConfusion(Confusion{TP: tp, FP: fp, TN: tn, FN: fn})
		out = append(out, ThresholdResult{
			Threshold:   t,
			YoudenJ:     m.Recall + m.Specificity - 1,
			F1:          m.F1,
			Precision:   m.Precision,
			Recall:      m.Recall,
			Specificity: m.Specificity,
		})
	}
	return out, nil
}

// BestThresholdYouden picks the threshold maximizing Youden's J
// statistic, J = sensitivity + specificity - 1. Ties are broken in
// favour of the lowest threshold (highest recall).
func BestThresholdYouden(y []int, scores []float64) (ThresholdResult, error) {
	all, err := evaluateThresholds(y, scores)
	if err != nil {
		return ThresholdResult{}, err
	}
	best := all[0]
	for _, r := range all[1:] {
		if r.YoudenJ > best.YoudenJ+1e-12 {
			best = r
		}
	}
	return best, nil
}

// BestThresholdF1 picks the threshold maximizing the F1 score.
// Ties are broken in favour of the lowest threshold.
func BestThresholdF1(y []int, scores []float64) (ThresholdResult, error) {
	all, err := evaluateThresholds(y, scores)
	if err != nil {
		return ThresholdResult{}, err
	}
	best := all[0]
	for _, r := range all[1:] {
		if r.F1 > best.F1+1e-12 {
			best = r
		}
	}
	return best, nil
}

// PredictAtThreshold converts scores to 0/1 labels.
func PredictAtThreshold(scores []float64, threshold float64) []int {
	out := make([]int, len(scores))
	for i, s := range scores {
		if s >= threshold {
			out[i] = 1
		}
	}
	return out
}
