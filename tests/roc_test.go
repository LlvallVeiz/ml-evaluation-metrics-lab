package tests

import (
	"testing"

	"github.com/LlvallVeiz/ml-evaluation-metrics-lab/internal/metrics"
)

func bothAUC(t *testing.T, y []int, scores []float64, want float64) {
	t.Helper()
	trap, err := metrics.AUCTrapezoid(y, scores)
	if err != nil {
		t.Fatal(err)
	}
	rank, err := metrics.AUCRank(y, scores)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "auc trapezoid", trap, want)
	approx(t, "auc rank", rank, want)
}

func TestAUCPerfectSeparation(t *testing.T) {
	bothAUC(t, []int{1, 1, 0, 0}, []float64{0.9, 0.8, 0.2, 0.1}, 1)
}

func TestAUCPerfectlyReversed(t *testing.T) {
	bothAUC(t, []int{1, 1, 0, 0}, []float64{0.1, 0.2, 0.8, 0.9}, 0)
}

// Chance level exactly: positives {0.9, 0.1} vs negatives {0.8, 0.2}
// win 2 of 4 pairs (0.9 beats both, 0.1 beats neither).
func TestAUCChanceLevel(t *testing.T) {
	bothAUC(t, []int{1, 0, 1, 0}, []float64{0.9, 0.8, 0.1, 0.2}, 0.5)
}

// Hand example: positives {0.9, 0.4} vs negatives {0.6, 0.1} win
// 2 + 1 = 3 of 4 pairs -> AUC 0.75.
func TestAUCHandExample(t *testing.T) {
	bothAUC(t, []int{1, 1, 0, 0}, []float64{0.9, 0.4, 0.6, 0.1}, 0.75)
}

// All scores tied: every pair is half a win -> AUC 0.5, and the ROC
// curve jumps straight from (0,0) to (1,1) in one diagonal step.
func TestAUCAllTied(t *testing.T) {
	y := []int{1, 0, 1, 0}
	scores := []float64{0.5, 0.5, 0.5, 0.5}
	bothAUC(t, y, scores, 0.5)
	points, err := metrics.ROCCurve(y, scores)
	if err != nil {
		t.Fatal(err)
	}
	if len(points) != 2 || points[0].Threshold != nil ||
		points[1].FPR != 1 || points[1].TPR != 1 {
		t.Errorf("roc points = %+v", points)
	}
}

// Partial tie: positive 0.5 vs negatives {0.5, 0.1} -> half win +
// full win = 1.5/2 = 0.75 by both methods.
func TestAUCPartialTie(t *testing.T) {
	bothAUC(t, []int{1, 0, 0}, []float64{0.5, 0.5, 0.1}, 0.75)
}

func TestROCCurveEndpointsAndMonotonicity(t *testing.T) {
	points, err := metrics.ROCCurve(
		[]int{1, 0, 1, 0, 1, 0},
		[]float64{0.9, 0.7, 0.6, 0.4, 0.3, 0.1})
	if err != nil {
		t.Fatal(err)
	}
	if points[0].FPR != 0 || points[0].TPR != 0 {
		t.Errorf("first point = %+v", points[0])
	}
	last := points[len(points)-1]
	if last.FPR != 1 || last.TPR != 1 {
		t.Errorf("last point = %+v", last)
	}
	for i := 1; i < len(points); i++ {
		if points[i].FPR < points[i-1].FPR || points[i].TPR < points[i-1].TPR {
			t.Errorf("curve decreases at %d: %+v -> %+v", i, points[i-1], points[i])
		}
	}
}

func TestAUCRequiresBothClasses(t *testing.T) {
	if _, err := metrics.AUCRank([]int{1, 1}, []float64{0.9, 0.8}); err == nil {
		t.Error("single class: want error")
	}
	if _, err := metrics.AUCTrapezoid([]int{0, 0}, []float64{0.9, 0.8}); err == nil {
		t.Error("single class: want error")
	}
	if _, err := metrics.AUCRank([]int{2, 0}, []float64{0.9, 0.8}); err == nil {
		t.Error("non-binary label: want error")
	}
}

// Hand example: y = 1,0,1 with scores 0.9,0.8,0.7.
// Thresholds: 0.9 -> R=1/2 P=1; 0.8 -> R=1/2 P=1/2; 0.7 -> R=1 P=2/3.
// AP = (1/2-0)*1 + (1/2-1/2)*(1/2) + (1-1/2)*(2/3) = 1/2 + 1/3 = 5/6.
func TestAveragePrecisionHandExample(t *testing.T) {
	ap, err := metrics.AveragePrecision([]int{1, 0, 1}, []float64{0.9, 0.8, 0.7})
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "average precision", ap, 5.0/6)
}

func TestAveragePrecisionPerfectAndWorst(t *testing.T) {
	ap, err := metrics.AveragePrecision([]int{1, 1, 0}, []float64{0.9, 0.8, 0.1})
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "ap perfect", ap, 1)
	// Positive ranked last: precision at full recall is 1/3.
	ap, err = metrics.AveragePrecision([]int{0, 0, 1}, []float64{0.9, 0.8, 0.1})
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "ap worst", ap, 1.0/3)
}

func TestPRCurveShape(t *testing.T) {
	points, err := metrics.PRCurve([]int{1, 0, 1}, []float64{0.9, 0.8, 0.7})
	if err != nil {
		t.Fatal(err)
	}
	if len(points) != 4 { // start point + 3 thresholds
		t.Fatalf("points = %+v", points)
	}
	if points[0].Recall != 0 || points[0].Precision != 1 || points[0].Threshold != nil {
		t.Errorf("first point = %+v", points[0])
	}
	approx(t, "final recall", points[3].Recall, 1)
	approx(t, "final precision", points[3].Precision, 2.0/3)
	if _, err := metrics.PRCurve([]int{0, 0}, []float64{0.9, 0.8}); err == nil {
		t.Error("no positives: want error")
	}
}
