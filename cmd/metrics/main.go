// Command metrics evaluates classifier predictions from a CSV file
// (y_true,y_score or y_true,y_pred) or from a deterministic synthetic
// demo dataset, printing a text report or JSON.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"

	"github.com/LlvallVeiz/ml-evaluation-metrics-lab/internal/metrics"
)

// Report is the full evaluation output. Pointer fields are nil when
// the input has no scores (y_pred only).
type Report struct {
	Source           string                      `json:"source"`
	N                int                         `json:"n"`
	PositiveRate     float64                     `json:"positive_rate"`
	Threshold        float64                     `json:"threshold"`
	Binary           metrics.BinaryMetrics       `json:"binary"`
	Multiclass       metrics.MulticlassMetrics   `json:"multiclass"`
	AUCTrapezoid     *float64                    `json:"roc_auc_trapezoid,omitempty"`
	AUCRank          *float64                    `json:"roc_auc_rank,omitempty"`
	AveragePrecision *float64                    `json:"average_precision,omitempty"`
	LogLoss          *float64                    `json:"log_loss,omitempty"`
	BrierScore       *float64                    `json:"brier_score,omitempty"`
	ECE              *float64                    `json:"ece,omitempty"`
	MCE              *float64                    `json:"mce,omitempty"`
	Calibration      []metrics.CalibrationBin    `json:"calibration_bins,omitempty"`
	BestYouden       *metrics.ThresholdResult    `json:"best_threshold_youden,omitempty"`
	BestF1           *metrics.ThresholdResult    `json:"best_threshold_f1,omitempty"`
	BootstrapAUC     *metrics.ConfidenceInterval `json:"bootstrap_auc_ci,omitempty"`
	BootstrapF1      *metrics.ConfidenceInterval `json:"bootstrap_f1_ci,omitempty"`
	ROCCurve         []metrics.ROCPoint          `json:"roc_curve,omitempty"`
	PRCurve          []metrics.PRPoint           `json:"pr_curve,omitempty"`
}

func main() {
	input := flag.String("input", "", "CSV file with y_true,y_score or y_true,y_pred columns")
	demo := flag.Bool("demo", false, "evaluate a deterministic synthetic dataset (n=200)")
	format := flag.String("format", "text", "output format: text or json")
	threshold := flag.Float64("threshold", 0.5, "decision threshold applied to y_score")
	bins := flag.Int("bins", 10, "calibration bins")
	bootstrap := flag.Int("bootstrap", 1000, "bootstrap resamples for AUC/F1 CIs (0 disables)")
	seed := flag.Uint64("seed", 42, "bootstrap / demo PRNG seed")
	flag.Parse()

	if err := run(*input, *demo, *format, *threshold, *bins, *bootstrap, *seed); err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func run(input string, demo bool, format string, threshold float64, bins, bootstrap int, seed uint64) error {
	if format != "text" && format != "json" {
		return fmt.Errorf("unknown -format %q, want text or json", format)
	}
	var ds metrics.Dataset
	source := input
	switch {
	case demo:
		ds = demoDataset(seed)
		source = fmt.Sprintf("synthetic demo (seed %d)", seed)
	case input != "":
		var err error
		ds, err = metrics.ReadCSVFile(input)
		if err != nil {
			return err
		}
	default:
		return fmt.Errorf("pass -input file.csv or -demo")
	}

	report, err := evaluate(source, ds, threshold, bins, bootstrap, seed)
	if err != nil {
		return err
	}
	if format == "json" {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	printText(report)
	return nil
}

func evaluate(source string, ds metrics.Dataset, threshold float64, bins, bootstrap int, seed uint64) (Report, error) {
	yPred := ds.YPred
	if ds.HasScore {
		for _, y := range ds.YTrue {
			if y != 0 && y != 1 {
				return Report{}, fmt.Errorf("y_score input needs binary y_true (0/1), got %d", y)
			}
		}
		if !ds.HasPred {
			yPred = metrics.PredictAtThreshold(ds.YScore, threshold)
		}
	}

	binary, err := metrics.Binary(ds.YTrue, yPred, 1)
	if err != nil {
		return Report{}, err
	}
	multi, err := metrics.Multiclass(ds.YTrue, yPred)
	if err != nil {
		return Report{}, err
	}
	positives := 0
	for _, y := range ds.YTrue {
		if y == 1 {
			positives++
		}
	}
	report := Report{
		Source:       source,
		N:            len(ds.YTrue),
		PositiveRate: float64(positives) / float64(len(ds.YTrue)),
		Threshold:    threshold,
		Binary:       binary,
		Multiclass:   multi,
	}

	if ds.HasScore {
		if err := fillScoreMetrics(&report, ds, bins); err != nil {
			return Report{}, err
		}
	}
	if bootstrap > 0 {
		f1CI, err := metrics.BootstrapF1(ds.YTrue, yPred, bootstrap, seed, 0.05)
		if err != nil {
			return Report{}, err
		}
		report.BootstrapF1 = &f1CI
		if ds.HasScore {
			aucCI, err := metrics.BootstrapAUC(ds.YTrue, ds.YScore, bootstrap, seed, 0.05)
			if err != nil {
				return Report{}, err
			}
			report.BootstrapAUC = &aucCI
		}
	}
	return report, nil
}

func fillScoreMetrics(report *Report, ds metrics.Dataset, bins int) error {
	aucTrap, err := metrics.AUCTrapezoid(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	aucRank, err := metrics.AUCRank(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	ap, err := metrics.AveragePrecision(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	logLoss, err := metrics.LogLoss(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	brier, err := metrics.BrierScore(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	calBins, ece, mce, err := metrics.Calibration(ds.YTrue, ds.YScore, bins)
	if err != nil {
		return err
	}
	youden, err := metrics.BestThresholdYouden(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	bestF1, err := metrics.BestThresholdF1(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	roc, err := metrics.ROCCurve(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	pr, err := metrics.PRCurve(ds.YTrue, ds.YScore)
	if err != nil {
		return err
	}
	report.AUCTrapezoid = &aucTrap
	report.AUCRank = &aucRank
	report.AveragePrecision = &ap
	report.LogLoss = &logLoss
	report.BrierScore = &brier
	report.ECE = &ece
	report.MCE = &mce
	report.Calibration = calBins
	report.BestYouden = &youden
	report.BestF1 = &bestF1
	report.ROCCurve = roc
	report.PRCurve = pr
	return nil
}

func printText(r Report) {
	b := r.Binary
	fmt.Printf("ML evaluation report — %s\n", r.Source)
	fmt.Printf("n=%d  positive_rate=%.4f  threshold=%.4f\n\n", r.N, r.PositiveRate, r.Threshold)
	fmt.Printf("Confusion (positive=1): TP=%d FP=%d TN=%d FN=%d\n",
		b.Confusion.TP, b.Confusion.FP, b.Confusion.TN, b.Confusion.FN)
	fmt.Printf("accuracy=%.4f precision=%.4f recall=%.4f specificity=%.4f\n",
		b.Accuracy, b.Precision, b.Recall, b.Specificity)
	fmt.Printf("f1=%.4f mcc=%.4f cohen_kappa=%.4f\n", b.F1, b.MCC, b.Kappa)
	fmt.Printf("multiclass: labels=%v matrix=%v macro_f1=%.4f micro_f1=%.4f kappa=%.4f\n",
		r.Multiclass.Labels, r.Multiclass.Matrix, r.Multiclass.MacroF1,
		r.Multiclass.MicroF1, r.Multiclass.Kappa)
	if r.AUCTrapezoid != nil {
		fmt.Printf("\nroc_auc (trapezoid)=%.4f  roc_auc (rank)=%.4f  average_precision=%.4f\n",
			*r.AUCTrapezoid, *r.AUCRank, *r.AveragePrecision)
		fmt.Printf("log_loss=%.4f  brier=%.4f  ece=%.4f  mce=%.4f\n",
			*r.LogLoss, *r.BrierScore, *r.ECE, *r.MCE)
		fmt.Println("\ncalibration bins [lower,upper) count mean_pred frac_pos:")
		for _, bin := range r.Calibration {
			fmt.Printf("  [%.2f,%.2f) n=%-4d mean=%.4f frac=%.4f\n",
				bin.Lower, bin.Upper, bin.Count, bin.MeanPredicted, bin.FractionPositive)
		}
		fmt.Printf("\nbest threshold (Youden J): t=%.4f J=%.4f recall=%.4f specificity=%.4f f1=%.4f\n",
			r.BestYouden.Threshold, r.BestYouden.YoudenJ, r.BestYouden.Recall,
			r.BestYouden.Specificity, r.BestYouden.F1)
		fmt.Printf("best threshold (F1):       t=%.4f f1=%.4f precision=%.4f recall=%.4f\n",
			r.BestF1.Threshold, r.BestF1.F1, r.BestF1.Precision, r.BestF1.Recall)
	}
	if r.BootstrapAUC != nil {
		fmt.Printf("bootstrap AUC 95%% CI: [%.4f, %.4f] (estimate %.4f, %d/%d resamples, seed %d)\n",
			r.BootstrapAUC.Lower, r.BootstrapAUC.Upper, r.BootstrapAUC.Estimate,
			r.BootstrapAUC.Used, r.BootstrapAUC.Iterations, r.BootstrapAUC.Seed)
	}
	if r.BootstrapF1 != nil {
		fmt.Printf("bootstrap F1  95%% CI: [%.4f, %.4f] (estimate %.4f, %d/%d resamples, seed %d)\n",
			r.BootstrapF1.Lower, r.BootstrapF1.Upper, r.BootstrapF1.Estimate,
			r.BootstrapF1.Used, r.BootstrapF1.Iterations, r.BootstrapF1.Seed)
	}
}

// demoDataset builds a deterministic synthetic set: 40% positives,
// scores drawn from overlapping bell-shaped distributions (mean 0.68
// for positives, 0.32 for negatives) so every metric lands in a
// realistic, non-trivial range. A local splitmix64 keeps the data
// identical across runs and Go versions.
func demoDataset(seed uint64) metrics.Dataset {
	state := seed
	next := func() float64 {
		state += 0x9E3779B97F4A7C15
		z := state
		z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
		z = (z ^ (z >> 27)) * 0x94D049BB133111EB
		z ^= z >> 31
		return float64(z>>11) / float64(1<<53)
	}
	// Irwin–Hall: mean of 12 uniforms is ~N(0.5, 1/12); rescale.
	normal := func(mean, sd float64) float64 {
		sum := 0.0
		for i := 0; i < 12; i++ {
			sum += next()
		}
		return mean + (sum-6)*sd
	}
	ds := metrics.Dataset{HasScore: true}
	for i := 0; i < 200; i++ {
		y := 0
		mean := 0.32
		if next() < 0.4 {
			y, mean = 1, 0.68
		}
		score := math.Min(0.999, math.Max(0.001, normal(mean, 0.18)))
		ds.YTrue = append(ds.YTrue, y)
		ds.YScore = append(ds.YScore, score)
	}
	return ds
}
