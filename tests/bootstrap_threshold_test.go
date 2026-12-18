package tests

import (
	"testing"

	"github.com/LlvallVeiz/ml-evaluation-metrics-lab/internal/metrics"
)

var (
	bootY      = []int{1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0}
	bootScores = []float64{0.9, 0.8, 0.7, 0.4, 0.6, 0.3, 0.2, 0.1, 0.85, 0.35, 0.65, 0.45}
)

func TestBootstrapAUCDeterministic(t *testing.T) {
	a, err := metrics.BootstrapAUC(bootY, bootScores, 500, 42, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	b, err := metrics.BootstrapAUC(bootY, bootScores, 500, 42, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	if a != b {
		t.Errorf("same seed gave different CIs: %+v vs %+v", a, b)
	}
	if a.Used+a.Skipped != a.Iterations {
		t.Errorf("used+skipped != iterations: %+v", a)
	}
	if a.Lower > a.Upper || a.Lower < 0 || a.Upper > 1 {
		t.Errorf("implausible CI: %+v", a)
	}
	// Estimate must be the plain AUC of the full sample.
	auc, err := metrics.AUCRank(bootY, bootScores)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "bootstrap estimate", a.Estimate, auc)
}

func TestBootstrapF1Deterministic(t *testing.T) {
	pred := metrics.PredictAtThreshold(bootScores, 0.5)
	a, err := metrics.BootstrapF1(bootY, pred, 500, 7, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	b, err := metrics.BootstrapF1(bootY, pred, 500, 7, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	if a != b {
		t.Errorf("same seed gave different CIs: %+v vs %+v", a, b)
	}
	if a.Lower > a.Upper || a.Lower < 0 || a.Upper > 1 {
		t.Errorf("implausible CI: %+v", a)
	}
}

// Perfect separation: every usable resample has AUC 1, so the CI
// collapses to [1, 1] regardless of seed.
func TestBootstrapAUCPerfectSeparationCollapses(t *testing.T) {
	ci, err := metrics.BootstrapAUC(
		[]int{1, 1, 0, 0}, []float64{0.9, 0.8, 0.2, 0.1}, 200, 1, 0.05)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "ci lower", ci.Lower, 1)
	approx(t, "ci upper", ci.Upper, 1)
}

func TestBootstrapValidation(t *testing.T) {
	if _, err := metrics.BootstrapAUC(bootY, bootScores, 5, 42, 0.05); err == nil {
		t.Error("too few iterations: want error")
	}
	if _, err := metrics.BootstrapAUC(bootY, bootScores, 100, 42, 1.5); err == nil {
		t.Error("alpha out of range: want error")
	}
	if _, err := metrics.BootstrapF1([]int{1}, []int{1, 0}, 100, 42, 0.05); err == nil {
		t.Error("length mismatch: want error")
	}
}

// Separable data: the only threshold with J = 1 (and F1 = 1) is the
// lowest positive score, 0.8.
func TestBestThresholdsSeparable(t *testing.T) {
	y := []int{0, 0, 1, 1}
	scores := []float64{0.1, 0.2, 0.8, 0.9}
	youden, err := metrics.BestThresholdYouden(y, scores)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "youden threshold", youden.Threshold, 0.8)
	approx(t, "youden J", youden.YoudenJ, 1)
	bestF1, err := metrics.BestThresholdF1(y, scores)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "f1 threshold", bestF1.Threshold, 0.8)
	approx(t, "f1", bestF1.F1, 1)
}

// Hand example: y=1,1,0,0 scores=0.9,0.4,0.6,0.1.
// t=0.9: sens 1/2 spec 1   J=1/2, F1=2/3
// t=0.6: sens 1/2 spec 1/2 J=0,   F1=1/2
// t=0.4: sens 1   spec 1/2 J=1/2, F1=4/5
// t=0.1: sens 1   spec 0   J=0,   F1=2/3
// Youden ties at t=0.9 and t=0.4; lowest threshold wins -> 0.4.
// F1 is maximal at t=0.4.
func TestBestThresholdsHandExample(t *testing.T) {
	y := []int{1, 1, 0, 0}
	scores := []float64{0.9, 0.4, 0.6, 0.1}
	youden, err := metrics.BestThresholdYouden(y, scores)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "youden threshold", youden.Threshold, 0.4)
	approx(t, "youden J", youden.YoudenJ, 0.5)
	bestF1, err := metrics.BestThresholdF1(y, scores)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "f1 threshold", bestF1.Threshold, 0.4)
	approx(t, "f1", bestF1.F1, 0.8)
	approx(t, "f1 precision", bestF1.Precision, 2.0/3)
	approx(t, "f1 recall", bestF1.Recall, 1)
}

func TestThresholdValidationAndPredict(t *testing.T) {
	if _, err := metrics.BestThresholdYouden([]int{1, 1}, []float64{0.9, 0.8}); err == nil {
		t.Error("single class: want error")
	}
	got := metrics.PredictAtThreshold([]float64{0.5, 0.49, 0.9}, 0.5)
	want := []int{1, 0, 1} // score == threshold predicts positive
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("pred[%d] = %d, want %d", i, got[i], want[i])
		}
	}
}
