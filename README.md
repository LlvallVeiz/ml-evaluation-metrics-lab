# ML Evaluation Metrics Lab

Machine-learning evaluation metrics implemented **from first principles in
Go, standard library only** — no ML library does the maths for you here.
Every metric is derived in code you can read end to end, and every formula
is pinned down by a hand-computed test.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## What it computes

- **Confusion matrix** (binary, any positive class) with accuracy,
  precision, recall/sensitivity, specificity, F1, **Matthews correlation
  coefficient**, and **Cohen's kappa**.
- **Multiclass** confusion matrix with macro and micro
  precision/recall/F1 and multiclass kappa.
- **ROC curve + AUC two ways**: trapezoidal integration of the swept
  curve, and the rank-based Mann–Whitney U statistic with average ranks
  for tied scores. The two agree (including under ties) — the tests
  prove it on hand-worked examples.
- **Precision–recall curve + average precision** (step-wise AP, the
  `average_precision_score` definition — not a trapezoidal integral,
  which is overly optimistic for PR curves).
- **Probabilistic scores**: log loss (clipped at 1e-15) and Brier score.
- **Calibration**: equal-width reliability bins, Expected Calibration
  Error (ECE) and Maximum Calibration Error (MCE).
- **Threshold selection**: Youden's J optimum and F1 optimum over every
  distinct score, with deterministic tie-breaking.
- **Bootstrap confidence intervals** for AUC and F1 using a hand-rolled
  splitmix64 PRNG, so a given seed reproduces the exact same interval
  on any platform and Go version.

## Quick start

Requires Go 1.23+; there are no dependencies to download.

```bash
# Deterministic synthetic demo (n=200, seed 42)
go run ./cmd/metrics -demo

# Your own predictions: CSV with y_true,y_score (probabilities)
go run ./cmd/metrics -input examples/sample_scores.csv

# Or hard labels, possibly multiclass: CSV with y_true,y_pred
go run ./cmd/metrics -input examples/sample_predictions.csv

# Machine-readable output (includes ROC/PR curve points)
go run ./cmd/metrics -input examples/sample_scores.csv -format json
```

Flags: `-threshold` (default 0.5), `-bins` calibration bins (default 10),
`-bootstrap` resamples (default 1000, `0` disables), `-seed` (default 42).

## Demo output (real run, seed 42)

The demo draws 200 synthetic samples (34.5% positive) whose scores come
from overlapping distributions centred at 0.68 (positives) and 0.32
(negatives). Actual output, abridged — full text in
[`examples/output.txt`](examples/output.txt):

```
Confusion (positive=1): TP=61 FP=24 TN=107 FN=8
accuracy=0.8400 precision=0.7176 recall=0.8841 specificity=0.8168
f1=0.7922 mcc=0.6740 cohen_kappa=0.6644

roc_auc (trapezoid)=0.9172  roc_auc (rank)=0.9172  average_precision=0.8537
log_loss=0.4387  brier=0.1387  ece=0.1377  mce=0.2721

best threshold (Youden J): t=0.4917 J=0.7298 recall=0.9130 specificity=0.8168 f1=0.8077
bootstrap AUC 95% CI: [0.8779, 0.9504] (estimate 0.9172, 1000/1000 resamples, seed 42)
bootstrap F1  95% CI: [0.7226, 0.8531] (estimate 0.7922, 1000/1000 resamples, seed 42)
```

Note the teaching point hiding in these numbers: ranking quality is
strong (AUC 0.9172) yet ECE is 0.1377 — the demo scores rank well but
are **not calibrated probabilities**. AUC cannot see that; calibration
metrics can. That is exactly why this lab reports both families.

On the 16-row [`examples/sample_scores.csv`](examples/sample_scores.csv)
the tool reports AUC 0.8750 by both methods, AP 0.8919, F1 0.8235 at
threshold 0.5, and a wide bootstrap AUC CI of [0.6727, 1.0000] — a
reminder that 16 samples pin down very little.

## Project layout

```
cmd/metrics/            CLI: CSV/demo input, text + JSON reports
internal/metrics/
  metrics.go            confusion matrix, binary + multiclass metrics
  roc.go                ROC/PR curves, AUC (trapezoid + rank), AP
  probabilistic.go      log loss, Brier score, calibration ECE/MCE
  threshold.go          Youden J and F1 threshold selection
  bootstrap.go          deterministic percentile bootstrap CIs
  csvio.go              y_true,y_score / y_true,y_pred parsing
tests/                  37 tests, hand-computed expected values
examples/               sample CSVs + captured real output
docs/RESEARCH.md        sources behind each metric
docs/DESIGN.md          design decisions and conventions
```

## Tests

```bash
go test ./... -count=1
go vet ./...
gofmt -l .
```

37 tests, all passing, with expected values worked out by hand in the
test comments — e.g. AUC exactly 1 (separable), 0 (reversed), 0.5
(chance and all-tied), 0.75 for a four-sample example; AP = 5/6 for a
three-sample PR example; log loss = ln 2 and Brier = 0.25 for coin-flip
probabilities; ECE/MCE from two-bin and count-weighted examples;
bootstrap determinism under a fixed seed.

## Conventions worth knowing

- Predict positive when `score >= threshold`.
- A metric with a zero denominator is reported as 0 (e.g. precision
  when nothing is predicted positive); kappa is 1 under perfect
  agreement.
- The first ROC/PR point carries a `null` threshold in JSON: it is the
  +∞ threshold (predict nothing positive), which JSON cannot encode.
- Bootstrap resamples containing a single class are skipped for AUC
  and counted in the report (`used`/`skipped`).

See [`docs/DESIGN.md`](docs/DESIGN.md) for the reasoning and
[`docs/RESEARCH.md`](docs/RESEARCH.md) for references.

## License

MIT — see [LICENSE](LICENSE).
