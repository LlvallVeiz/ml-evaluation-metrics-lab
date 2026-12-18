package tests

import (
	"math"
	"testing"

	"github.com/LlvallVeiz/ml-evaluation-metrics-lab/internal/metrics"
)

// Coin-flip probabilities: log loss = ln 2, Brier = 0.25.
func TestLogLossAndBrierCoinFlip(t *testing.T) {
	y := []int{1, 0}
	p := []float64{0.5, 0.5}
	ll, err := metrics.LogLoss(y, p)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "log loss", ll, math.Ln2)
	brier, err := metrics.BrierScore(y, p)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "brier", brier, 0.25)
}

func TestLogLossAndBrierPerfect(t *testing.T) {
	y := []int{1, 0}
	p := []float64{1, 0}
	ll, err := metrics.LogLoss(y, p)
	if err != nil {
		t.Fatal(err)
	}
	// Clipping at 1e-15 keeps this finite but effectively zero.
	if ll < 0 || ll > 1e-12 {
		t.Errorf("log loss perfect = %v", ll)
	}
	brier, err := metrics.BrierScore(y, p)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "brier perfect", brier, 0)
}

// Confidently wrong: clipping bounds the penalty at -ln(1e-15).
func TestLogLossConfidentlyWrongIsFinite(t *testing.T) {
	ll, err := metrics.LogLoss([]int{1}, []float64{0})
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "log loss clipped", ll, -math.Log(1e-15))
}

// Hand example: y=1,0,1,0 p=0.8,0.2,0.6,0.4.
// Brier = (0.04+0.04+0.16+0.16)/4 = 0.1.
// LogLoss = -(ln0.8+ln0.8+ln0.6+ln0.6)/4.
func TestProbabilisticHandExample(t *testing.T) {
	y := []int{1, 0, 1, 0}
	p := []float64{0.8, 0.2, 0.6, 0.4}
	brier, err := metrics.BrierScore(y, p)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "brier", brier, 0.1)
	ll, err := metrics.LogLoss(y, p)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "log loss", ll, -(2*math.Log(0.8)+2*math.Log(0.6))/4)
}

// Two bins: p=0.1 (y=0) in [0,0.5), p=0.9 (y=1) in [0.5,1].
// Gaps are |0-0.1| and |1-0.9|, so ECE = MCE = 0.1.
func TestCalibrationHandExample(t *testing.T) {
	bins, ece, mce, err := metrics.Calibration([]int{0, 1}, []float64{0.1, 0.9}, 2)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "ece", ece, 0.1)
	approx(t, "mce", mce, 0.1)
	if bins[0].Count != 1 || bins[1].Count != 1 {
		t.Errorf("bins = %+v", bins)
	}
	approx(t, "bin0 mean", bins[0].MeanPredicted, 0.1)
	approx(t, "bin1 frac", bins[1].FractionPositive, 1)
}

// Perfectly calibrated in aggregate with one bin: mean predicted
// 0.5, fraction positive 0.5 -> ECE = MCE = 0.
func TestCalibrationPerfectSingleBin(t *testing.T) {
	_, ece, mce, err := metrics.Calibration(
		[]int{1, 0, 1, 0}, []float64{0.5, 0.5, 0.5, 0.5}, 1)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "ece", ece, 0)
	approx(t, "mce", mce, 0)
}

// p = 1.0 must land in the last bin, not past the end.
func TestCalibrationProbabilityOneInLastBin(t *testing.T) {
	bins, _, _, err := metrics.Calibration([]int{1}, []float64{1}, 10)
	if err != nil {
		t.Fatal(err)
	}
	if bins[9].Count != 1 {
		t.Errorf("bins = %+v", bins)
	}
}

// ECE weights bins by count; MCE takes the worst bin.
// Bin A (9 samples): p=0.05, all y=0 -> gap 0.05.
// Bin B (1 sample):  p=0.95, y=0     -> gap 0.95.
// ECE = 0.9*0.05 + 0.1*0.95 = 0.14; MCE = 0.95.
func TestCalibrationECEWeightsByCount(t *testing.T) {
	y := []int{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	p := []float64{0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.95}
	_, ece, mce, err := metrics.Calibration(y, p, 2)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "ece", ece, 0.14)
	approx(t, "mce", mce, 0.95)
}

func TestProbabilisticValidation(t *testing.T) {
	if _, err := metrics.LogLoss([]int{1}, []float64{1.2}); err == nil {
		t.Error("p > 1: want error")
	}
	if _, err := metrics.BrierScore([]int{1}, []float64{-0.1}); err == nil {
		t.Error("p < 0: want error")
	}
	if _, _, _, err := metrics.Calibration([]int{1}, []float64{0.5}, 0); err == nil {
		t.Error("nBins 0: want error")
	}
}
