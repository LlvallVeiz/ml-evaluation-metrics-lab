// Package metrics implements machine-learning evaluation metrics from
// first principles using only the Go standard library: confusion-matrix
// metrics (binary and multiclass), ROC/PR curves, probabilistic scores,
// calibration error, threshold selection, and deterministic bootstrap
// confidence intervals.
package metrics

import (
	"fmt"
	"math"
	"sort"
)

// Confusion holds the four cells of a binary confusion matrix.
type Confusion struct {
	TP int `json:"tp"`
	FP int `json:"fp"`
	TN int `json:"tn"`
	FN int `json:"fn"`
}

// Total returns the number of samples in the matrix.
func (c Confusion) Total() int { return c.TP + c.FP + c.TN + c.FN }

// BinaryMetrics bundles the scalar metrics derived from a Confusion.
type BinaryMetrics struct {
	Confusion   Confusion `json:"confusion"`
	Accuracy    float64   `json:"accuracy"`
	Precision   float64   `json:"precision"`
	Recall      float64   `json:"recall"` // sensitivity / true positive rate
	Specificity float64   `json:"specificity"`
	F1          float64   `json:"f1"`
	MCC         float64   `json:"mcc"`
	Kappa       float64   `json:"cohen_kappa"`
}

// ConfusionFromLabels builds a binary confusion matrix treating
// `positive` as the positive class and every other label as negative.
func ConfusionFromLabels(yTrue, yPred []int, positive int) (Confusion, error) {
	if err := checkPair(len(yTrue), len(yPred)); err != nil {
		return Confusion{}, err
	}
	var c Confusion
	for i := range yTrue {
		t, p := yTrue[i] == positive, yPred[i] == positive
		switch {
		case t && p:
			c.TP++
		case !t && p:
			c.FP++
		case !t && !p:
			c.TN++
		default:
			c.FN++
		}
	}
	return c, nil
}

// MetricsFromConfusion derives every scalar binary metric. A metric
// whose denominator is zero is reported as 0 (the usual convention,
// e.g. precision when nothing is predicted positive), except kappa,
// which is 1 when agreement is perfect and chance agreement is total.
func MetricsFromConfusion(c Confusion) BinaryMetrics {
	n := float64(c.Total())
	m := BinaryMetrics{Confusion: c}
	if n == 0 {
		return m
	}
	tp, fp, tn, fn := float64(c.TP), float64(c.FP), float64(c.TN), float64(c.FN)
	m.Accuracy = (tp + tn) / n
	m.Precision = ratio(tp, tp+fp)
	m.Recall = ratio(tp, tp+fn)
	m.Specificity = ratio(tn, tn+fp)
	m.F1 = ratio(2*tp, 2*tp+fp+fn)
	// Matthews correlation coefficient.
	den := math.Sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
	if den > 0 {
		m.MCC = (tp*tn - fp*fn) / den
	}
	m.Kappa = kappa(m.Accuracy, ((tp+fp)*(tp+fn)+(fn+tn)*(fp+tn))/(n*n))
	return m
}

// Binary evaluates predicted labels against true labels for one
// positive class.
func Binary(yTrue, yPred []int, positive int) (BinaryMetrics, error) {
	c, err := ConfusionFromLabels(yTrue, yPred, positive)
	if err != nil {
		return BinaryMetrics{}, err
	}
	return MetricsFromConfusion(c), nil
}

// MulticlassMetrics bundles a full confusion matrix with macro and
// micro averages. Matrix[i][j] counts samples whose true label is
// Labels[i] and whose predicted label is Labels[j].
type MulticlassMetrics struct {
	Labels         []int   `json:"labels"`
	Matrix         [][]int `json:"confusion_matrix"`
	Accuracy       float64 `json:"accuracy"`
	MacroPrecision float64 `json:"macro_precision"`
	MacroRecall    float64 `json:"macro_recall"`
	MacroF1        float64 `json:"macro_f1"`
	MicroPrecision float64 `json:"micro_precision"`
	MicroRecall    float64 `json:"micro_recall"`
	MicroF1        float64 `json:"micro_f1"`
	Kappa          float64 `json:"cohen_kappa"`
}

// Multiclass builds the confusion matrix over the sorted union of
// labels seen in yTrue and yPred and computes macro/micro averages.
// Macro averages weight every class equally; micro averages pool the
// per-class TP/FP/FN counts first (for single-label problems all three
// micro scores equal accuracy).
func Multiclass(yTrue, yPred []int) (MulticlassMetrics, error) {
	if err := checkPair(len(yTrue), len(yPred)); err != nil {
		return MulticlassMetrics{}, err
	}
	seen := map[int]bool{}
	for _, v := range yTrue {
		seen[v] = true
	}
	for _, v := range yPred {
		seen[v] = true
	}
	labels := make([]int, 0, len(seen))
	for v := range seen {
		labels = append(labels, v)
	}
	sort.Ints(labels)
	index := make(map[int]int, len(labels))
	for i, v := range labels {
		index[v] = i
	}
	k := len(labels)
	matrix := make([][]int, k)
	for i := range matrix {
		matrix[i] = make([]int, k)
	}
	for i := range yTrue {
		matrix[index[yTrue[i]]][index[yPred[i]]]++
	}

	out := MulticlassMetrics{Labels: labels, Matrix: matrix}
	n := float64(len(yTrue))
	rowSum := make([]float64, k)
	colSum := make([]float64, k)
	var correct, sumTP, sumFP, sumFN float64
	for i := 0; i < k; i++ {
		for j := 0; j < k; j++ {
			v := float64(matrix[i][j])
			rowSum[i] += v
			colSum[j] += v
		}
		correct += float64(matrix[i][i])
	}
	// Column sums are complete only after the full pass above.
	for i := 0; i < k; i++ {
		tp := float64(matrix[i][i])
		fp := colSum[i] - tp
		fn := rowSum[i] - tp
		out.MacroPrecision += ratio(tp, tp+fp)
		out.MacroRecall += ratio(tp, tp+fn)
		out.MacroF1 += ratio(2*tp, 2*tp+fp+fn)
		sumTP += tp
		sumFP += fp
		sumFN += fn
	}
	out.Accuracy = correct / n
	out.MacroPrecision /= float64(k)
	out.MacroRecall /= float64(k)
	out.MacroF1 /= float64(k)
	out.MicroPrecision = ratio(sumTP, sumTP+sumFP)
	out.MicroRecall = ratio(sumTP, sumTP+sumFN)
	out.MicroF1 = ratio(2*sumTP, 2*sumTP+sumFP+sumFN)
	pe := 0.0
	for i := 0; i < k; i++ {
		pe += rowSum[i] * colSum[i]
	}
	out.Kappa = kappa(out.Accuracy, pe/(n*n))
	return out, nil
}

// kappa computes Cohen's kappa from observed and chance agreement.
func kappa(po, pe float64) float64 {
	if pe >= 1 {
		if po >= 1 {
			return 1
		}
		return 0
	}
	return (po - pe) / (1 - pe)
}

func ratio(num, den float64) float64 {
	if den == 0 {
		return 0
	}
	return num / den
}

func checkPair(nTrue, nPred int) error {
	if nTrue == 0 {
		return fmt.Errorf("metrics: empty input")
	}
	if nTrue != nPred {
		return fmt.Errorf("metrics: length mismatch: %d true vs %d predicted", nTrue, nPred)
	}
	return nil
}

// checkBinaryScores validates 0/1 labels plus finite scores and
// returns the positive/negative counts. Scores may be any finite
// value (ranking metrics do not need probabilities).
func checkBinaryScores(y []int, scores []float64) (pos, neg int, err error) {
	if err := checkPair(len(y), len(scores)); err != nil {
		return 0, 0, err
	}
	for i := range y {
		switch y[i] {
		case 1:
			pos++
		case 0:
			neg++
		default:
			return 0, 0, fmt.Errorf("metrics: label at %d is %d, want 0 or 1", i, y[i])
		}
		if math.IsNaN(scores[i]) || math.IsInf(scores[i], 0) {
			return 0, 0, fmt.Errorf("metrics: score at %d is not finite: %v", i, scores[i])
		}
	}
	return pos, neg, nil
}

// checkProbabilities additionally requires scores inside [0, 1].
func checkProbabilities(y []int, p []float64) error {
	if _, _, err := checkBinaryScores(y, p); err != nil {
		return err
	}
	for i, v := range p {
		if v < 0 || v > 1 {
			return fmt.Errorf("metrics: probability at %d is %v, want within [0,1]", i, v)
		}
	}
	return nil
}
