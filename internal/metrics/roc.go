package metrics

import (
	"fmt"
	"sort"
)

// ROCPoint is one point on the ROC curve. Threshold is nil for the
// initial (0, 0) point, which corresponds to a threshold of +Inf
// (predict nothing positive); a nil pointer also keeps the value
// JSON-marshalable, unlike +Inf.
type ROCPoint struct {
	FPR       float64  `json:"fpr"`
	TPR       float64  `json:"tpr"`
	Threshold *float64 `json:"threshold"`
}

// PRPoint is one point on the precision-recall curve. Threshold is
// nil for the conventional starting point (recall 0, precision 1).
type PRPoint struct {
	Recall    float64  `json:"recall"`
	Precision float64  `json:"precision"`
	Threshold *float64 `json:"threshold"`
}

// distinctThresholds returns the unique scores in descending order.
func distinctThresholds(scores []float64) []float64 {
	seen := make(map[float64]bool, len(scores))
	out := make([]float64, 0, len(scores))
	for _, s := range scores {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	sort.Sort(sort.Reverse(sort.Float64Slice(out)))
	return out
}

// countsAt returns TP/FP when predicting positive for score >= t.
func countsAt(y []int, scores []float64, t float64) (tp, fp int) {
	for i := range y {
		if scores[i] >= t {
			if y[i] == 1 {
				tp++
			} else {
				fp++
			}
		}
	}
	return tp, fp
}

// ROCCurve sweeps every distinct score as a threshold (predict
// positive when score >= threshold) and returns the (FPR, TPR)
// points from (0, 0) to (1, 1). Tied scores enter together, which is
// what makes the trapezoidal area match the tie-corrected rank AUC.
func ROCCurve(y []int, scores []float64) ([]ROCPoint, error) {
	pos, neg, err := checkBinaryScores(y, scores)
	if err != nil {
		return nil, err
	}
	if pos == 0 || neg == 0 {
		return nil, fmt.Errorf("metrics: ROC needs both classes, got %d positive and %d negative", pos, neg)
	}
	points := []ROCPoint{{FPR: 0, TPR: 0, Threshold: nil}}
	for _, t := range distinctThresholds(scores) {
		tp, fp := countsAt(y, scores, t)
		thr := t
		points = append(points, ROCPoint{
			FPR:       float64(fp) / float64(neg),
			TPR:       float64(tp) / float64(pos),
			Threshold: &thr,
		})
	}
	return points, nil
}

// AUCTrapezoid integrates the ROC curve with the trapezoid rule.
func AUCTrapezoid(y []int, scores []float64) (float64, error) {
	points, err := ROCCurve(y, scores)
	if err != nil {
		return 0, err
	}
	area := 0.0
	for i := 1; i < len(points); i++ {
		width := points[i].FPR - points[i-1].FPR
		area += width * (points[i].TPR + points[i-1].TPR) / 2
	}
	return area, nil
}

// AUCRank computes AUC via the Mann-Whitney U statistic: the
// probability that a random positive outranks a random negative,
// counting ties as half a win. Ranks are ascending with ties sharing
// their average rank.
func AUCRank(y []int, scores []float64) (float64, error) {
	pos, neg, err := checkBinaryScores(y, scores)
	if err != nil {
		return 0, err
	}
	if pos == 0 || neg == 0 {
		return 0, fmt.Errorf("metrics: AUC needs both classes, got %d positive and %d negative", pos, neg)
	}
	type item struct {
		score float64
		label int
	}
	items := make([]item, len(y))
	for i := range y {
		items[i] = item{scores[i], y[i]}
	}
	sort.Slice(items, func(a, b int) bool { return items[a].score < items[b].score })

	rankSumPos := 0.0
	for i := 0; i < len(items); {
		j := i
		for j < len(items) && items[j].score == items[i].score {
			j++
		}
		// Tied block occupies ranks i+1 .. j (1-based); average rank:
		avgRank := float64(i+1+j) / 2
		for k := i; k < j; k++ {
			if items[k].label == 1 {
				rankSumPos += avgRank
			}
		}
		i = j
	}
	u := rankSumPos - float64(pos*(pos+1))/2
	return u / float64(pos*neg), nil
}

// PRCurve sweeps every distinct score as a threshold and returns
// (recall, precision) points, starting at the conventional
// (0, 1) point and ending at recall 1.
func PRCurve(y []int, scores []float64) ([]PRPoint, error) {
	pos, _, err := checkBinaryScores(y, scores)
	if err != nil {
		return nil, err
	}
	if pos == 0 {
		return nil, fmt.Errorf("metrics: PR curve needs at least one positive sample")
	}
	points := []PRPoint{{Recall: 0, Precision: 1, Threshold: nil}}
	for _, t := range distinctThresholds(scores) {
		tp, fp := countsAt(y, scores, t)
		thr := t
		points = append(points, PRPoint{
			Recall:    float64(tp) / float64(pos),
			Precision: ratio(float64(tp), float64(tp+fp)),
			Threshold: &thr,
		})
	}
	return points, nil
}

// AveragePrecision is the step-wise area under the PR curve,
// AP = sum over thresholds of (R_n - R_{n-1}) * P_n, the definition
// used by scikit-learn's average_precision_score. It is not a
// trapezoidal integral: linear interpolation between PR points is
// overly optimistic (Saito & Rehmsmeier, 2015).
func AveragePrecision(y []int, scores []float64) (float64, error) {
	points, err := PRCurve(y, scores)
	if err != nil {
		return 0, err
	}
	ap := 0.0
	for i := 1; i < len(points); i++ {
		ap += (points[i].Recall - points[i-1].Recall) * points[i].Precision
	}
	return ap, nil
}
