package tests

import (
	"math"
	"strings"
	"testing"

	"github.com/LlvallVeiz/ml-evaluation-metrics-lab/internal/metrics"
)

func approx(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-9 {
		t.Errorf("%s = %v, want %v", name, got, want)
	}
}

// Hand example: TP=2 FP=1 TN=2 FN=1, N=6.
// accuracy=precision=recall=specificity=F1=2/3.
// MCC=(2*2-1*1)/sqrt(3*3*3*3)=3/9=1/3.
// kappa: po=2/3, pe=(3*3+3*3)/36=1/2, kappa=(2/3-1/2)/(1/2)=1/3.
func TestBinaryHandExample(t *testing.T) {
	m, err := metrics.Binary(
		[]int{1, 1, 0, 0, 1, 0},
		[]int{1, 0, 0, 0, 1, 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if m.Confusion != (metrics.Confusion{TP: 2, FP: 1, TN: 2, FN: 1}) {
		t.Errorf("confusion = %+v", m.Confusion)
	}
	approx(t, "accuracy", m.Accuracy, 2.0/3)
	approx(t, "precision", m.Precision, 2.0/3)
	approx(t, "recall", m.Recall, 2.0/3)
	approx(t, "specificity", m.Specificity, 2.0/3)
	approx(t, "f1", m.F1, 2.0/3)
	approx(t, "mcc", m.MCC, 1.0/3)
	approx(t, "kappa", m.Kappa, 1.0/3)
}

func TestBinaryPerfect(t *testing.T) {
	m, err := metrics.Binary([]int{1, 0, 1, 0}, []int{1, 0, 1, 0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "accuracy", m.Accuracy, 1)
	approx(t, "f1", m.F1, 1)
	approx(t, "mcc", m.MCC, 1)
	approx(t, "kappa", m.Kappa, 1)
}

// Predicting all-negative: precision denominator is 0 -> 0 by
// convention; accuracy 1/2, recall 0, specificity 1, MCC 0 (a factor
// of its denominator is 0), kappa 0 (po = pe = 1/2).
func TestBinaryAllNegativePrediction(t *testing.T) {
	m, err := metrics.Binary([]int{1, 0}, []int{0, 0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "accuracy", m.Accuracy, 0.5)
	approx(t, "precision", m.Precision, 0)
	approx(t, "recall", m.Recall, 0)
	approx(t, "specificity", m.Specificity, 1)
	approx(t, "f1", m.F1, 0)
	approx(t, "mcc", m.MCC, 0)
	approx(t, "kappa", m.Kappa, 0)
}

// Positive class need not be 1: here positive=7, TP=1 FN=1 TN=1 FP=0.
func TestBinaryCustomPositiveClass(t *testing.T) {
	m, err := metrics.Binary([]int{7, 7, 3}, []int{7, 3, 3}, 7)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "precision", m.Precision, 1)
	approx(t, "recall", m.Recall, 0.5)
	approx(t, "f1", m.F1, 2.0/3)
}

// Hand example (3 classes):
//
//	true\pred 0 1 2     per-class precision: 1/2, 2/3, 1   macro = 13/18
//	0         1 1 0     per-class recall:    1/2, 1,   1/2 macro = 2/3
//	1         0 2 0     per-class F1:        1/2, 4/5, 2/3 macro = 59/90
//	2         1 0 1     accuracy = micro P/R/F1 = 4/6
//	kappa: po=2/3, pe=(2*2+2*3+2*1)/36=1/3, kappa=1/2.
func TestMulticlassHandExample(t *testing.T) {
	m, err := metrics.Multiclass(
		[]int{0, 0, 1, 1, 2, 2},
		[]int{0, 1, 1, 1, 2, 0})
	if err != nil {
		t.Fatal(err)
	}
	want := [][]int{{1, 1, 0}, {0, 2, 0}, {1, 0, 1}}
	for i := range want {
		for j := range want[i] {
			if m.Matrix[i][j] != want[i][j] {
				t.Errorf("matrix[%d][%d] = %d, want %d", i, j, m.Matrix[i][j], want[i][j])
			}
		}
	}
	approx(t, "accuracy", m.Accuracy, 2.0/3)
	approx(t, "macro precision", m.MacroPrecision, 13.0/18)
	approx(t, "macro recall", m.MacroRecall, 2.0/3)
	approx(t, "macro f1", m.MacroF1, 59.0/90)
	approx(t, "micro precision", m.MicroPrecision, 2.0/3)
	approx(t, "micro recall", m.MicroRecall, 2.0/3)
	approx(t, "micro f1", m.MicroF1, 2.0/3)
	approx(t, "kappa", m.Kappa, 0.5)
}

// A label that appears only in predictions still gets a row/column.
func TestMulticlassLabelOnlyInPredictions(t *testing.T) {
	m, err := metrics.Multiclass([]int{0, 0}, []int{0, 5})
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Labels) != 2 || m.Labels[1] != 5 {
		t.Errorf("labels = %v", m.Labels)
	}
	approx(t, "accuracy", m.Accuracy, 0.5)
}

func TestBinaryValidationErrors(t *testing.T) {
	if _, err := metrics.Binary(nil, nil, 1); err == nil {
		t.Error("empty input: want error")
	}
	if _, err := metrics.Binary([]int{1}, []int{1, 0}, 1); err == nil {
		t.Error("length mismatch: want error")
	}
	if _, err := metrics.Multiclass([]int{1, 2}, []int{1}); err == nil {
		t.Error("multiclass length mismatch: want error")
	}
}

func TestParseCSVScores(t *testing.T) {
	ds, err := metrics.ParseCSV(strings.NewReader("y_true,y_score\n1,0.9\n0,0.2\n"))
	if err != nil {
		t.Fatal(err)
	}
	if !ds.HasScore || ds.HasPred || len(ds.YTrue) != 2 || ds.YScore[0] != 0.9 {
		t.Errorf("dataset = %+v", ds)
	}
}

func TestParseCSVPredictions(t *testing.T) {
	ds, err := metrics.ParseCSV(strings.NewReader("y_true, y_pred\n2,2\n1,0\n"))
	if err != nil {
		t.Fatal(err)
	}
	if !ds.HasPred || ds.HasScore || ds.YPred[1] != 0 {
		t.Errorf("dataset = %+v", ds)
	}
}

func TestParseCSVErrors(t *testing.T) {
	cases := map[string]string{
		"no y_true":        "label,y_score\n1,0.5\n",
		"no score or pred": "y_true,other\n1,2\n",
		"score above 1":    "y_true,y_score\n1,1.5\n",
		"non-integer true": "y_true,y_pred\na,1\n",
		"header only":      "y_true,y_score\n",
		"ragged row":       "y_true,y_score\n1\n",
	}
	for name, input := range cases {
		if _, err := metrics.ParseCSV(strings.NewReader(input)); err == nil {
			t.Errorf("%s: want error", name)
		}
	}
}
