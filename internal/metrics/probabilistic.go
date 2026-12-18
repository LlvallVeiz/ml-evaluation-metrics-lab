package metrics

import (
	"fmt"
	"math"
)

// LogLossEpsilon is the clipping bound applied before taking logs so
// a confidently wrong probability of exactly 0 or 1 yields a large
// finite penalty instead of +Inf.
const LogLossEpsilon = 1e-15

// LogLoss is the mean negative log-likelihood of the true labels
// under predicted probabilities p (binary cross-entropy), in nats.
func LogLoss(y []int, p []float64) (float64, error) {
	if err := checkProbabilities(y, p); err != nil {
		return 0, err
	}
	sum := 0.0
	for i := range y {
		q := math.Min(math.Max(p[i], LogLossEpsilon), 1-LogLossEpsilon)
		if y[i] == 1 {
			sum -= math.Log(q)
		} else {
			sum -= math.Log(1 - q)
		}
	}
	return sum / float64(len(y)), nil
}

// BrierScore is the mean squared error between predicted
// probabilities and 0/1 outcomes. Lower is better; 0 is perfect.
func BrierScore(y []int, p []float64) (float64, error) {
	if err := checkProbabilities(y, p); err != nil {
		return 0, err
	}
	sum := 0.0
	for i := range y {
		d := p[i] - float64(y[i])
		sum += d * d
	}
	return sum / float64(len(y)), nil
}

// CalibrationBin is one equal-width reliability bin. MeanPredicted
// and FractionPositive are 0 for an empty bin.
type CalibrationBin struct {
	Lower            float64 `json:"lower"`
	Upper            float64 `json:"upper"`
	Count            int     `json:"count"`
	MeanPredicted    float64 `json:"mean_predicted"`
	FractionPositive float64 `json:"fraction_positive"`
}

// Calibration groups predictions into nBins equal-width bins over
// [0, 1] (the last bin includes 1.0) and returns the bins together
// with the Expected and Maximum Calibration Error:
//
//	ECE = sum_b (count_b / N) * |fractionPositive_b - meanPredicted_b|
//	MCE = max_b |fractionPositive_b - meanPredicted_b|  (non-empty bins)
func Calibration(y []int, p []float64, nBins int) (bins []CalibrationBin, ece, mce float64, err error) {
	if err := checkProbabilities(y, p); err != nil {
		return nil, 0, 0, err
	}
	if nBins < 1 {
		return nil, 0, 0, fmt.Errorf("metrics: nBins must be >= 1, got %d", nBins)
	}
	bins = make([]CalibrationBin, nBins)
	for i := range bins {
		bins[i].Lower = float64(i) / float64(nBins)
		bins[i].Upper = float64(i+1) / float64(nBins)
	}
	for i := range y {
		idx := int(p[i] * float64(nBins))
		if idx >= nBins { // p == 1.0 belongs to the last bin
			idx = nBins - 1
		}
		bins[idx].Count++
		bins[idx].MeanPredicted += p[i]
		bins[idx].FractionPositive += float64(y[i])
	}
	n := float64(len(y))
	for i := range bins {
		if bins[i].Count == 0 {
			continue
		}
		c := float64(bins[i].Count)
		bins[i].MeanPredicted /= c
		bins[i].FractionPositive /= c
		gap := math.Abs(bins[i].FractionPositive - bins[i].MeanPredicted)
		ece += (c / n) * gap
		if gap > mce {
			mce = gap
		}
	}
	return bins, ece, mce, nil
}
