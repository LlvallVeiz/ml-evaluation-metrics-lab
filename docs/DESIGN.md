# Design

## Goals

- Implement evaluation metrics from first principles, readable end to
  end, with **zero dependencies** beyond the Go standard library.
- Every formula verified by a hand-computed test, not by comparing
  against another library's output.
- Deterministic everywhere: same input (and seed) → byte-identical
  report, on any platform.

## Layout

The maths lives in `internal/metrics`, one file per metric family
(confusion/multiclass, ROC/PR, probabilistic/calibration, threshold,
bootstrap, CSV). `cmd/metrics` is a thin CLI: parse flags, load CSV or
generate the demo set, call the library, render text or JSON. Tests
sit in `tests/` as a black-box package importing the library the same
way the CLI does, so they exercise the public API only.

## Key decisions

### Two AUC implementations, on purpose

`AUCTrapezoid` sweeps thresholds and integrates; `AUCRank` uses
average ranks (Mann–Whitney). They are mathematically equivalent only
if tied scores are handled correctly in both, so keeping both turns a
classic subtle bug into a testable invariant. The CLI prints both.

### Ties enter the ROC curve together

Thresholds are the *distinct* scores; predicting `score >= t` moves
all samples sharing a score in one step. The resulting diagonal
segment is what makes trapezoidal AUC equal the tie-corrected rank
AUC (all-tied scores give exactly 0.5, verified in tests).

### Step-wise average precision

AP = Σ (R_n − R_{n−1}) · P_n over distinct thresholds. No trapezoidal
PR area is offered, because linear interpolation between PR points is
known to be overly optimistic (Saito & Rehmsmeier, 2015).

### Null threshold for the first curve point

The ROC origin (0, 0) and PR start (recall 0, precision 1) correspond
to threshold +∞. Points carry `Threshold *float64`, `nil` for that
first point — honest in Go and encodable as JSON `null`, unlike +Inf.

### Zero-denominator convention

Precision/recall/F1/specificity/MCC with a zero denominator report 0
(the scikit-learn `zero_division=0` convention), documented rather
than returning NaN, so reports stay finite and JSON-safe. The one
exception is kappa under total chance agreement (p_e = 1): 1 when
agreement is perfect, else 0.

### Log-loss clipping

Probabilities are clipped to [1e-15, 1−1e-15] before the logarithm,
so a confidently wrong 0.0 costs −ln(1e-15) ≈ 34.54 nats instead of
+Inf. The bound is exported as `LogLossEpsilon`.

### Calibration bins

Equal-width bins over [0, 1]; the last bin is closed so p = 1.0 is
counted. Empty bins report count 0 and are excluded from ECE/MCE.
ECE weights each bin's gap by its share of samples; MCE is the worst
non-empty bin gap. Bin count is a CLI flag because ECE is sensitive
to it on small samples.

### Threshold tie-breaking

Youden-J and F1 optima are searched over ascending distinct scores
and only replaced on a strict improvement (> 1e-12), so ties resolve
to the **lowest** threshold — the highest-recall operating point.
This is a deliberate, documented choice, asserted in tests.

### Deterministic bootstrap

Resampling uses a hand-rolled splitmix64 PRNG instead of `math/rand`,
whose stream is not guaranteed stable across Go versions. Percentile
intervals: lower index ⌊(α/2)·m⌋, upper ⌈(1−α/2)·m⌉−1 over m usable
resamples. AUC resamples containing one class are skipped and counted
(`used`/`skipped` in the report) rather than silently dropped or
faked. Minimum 10 iterations; α must lie in (0, 1).

### Demo data

`-demo` generates 200 samples with the same splitmix64 stream: 40%
positive rate in expectation, scores from overlapping bell-shaped
(Irwin–Hall) distributions centred at 0.68/0.32. The scores rank well
(AUC 0.9172 at seed 42) but are deliberately not calibrated
probabilities (ECE 0.1377), so the report demonstrates why ranking
and calibration metrics are both needed.

### CSV contract

Header must contain `y_true` plus `y_score` (probabilities in [0, 1],
binary `y_true`) and/or `y_pred` (integer labels, multiclass allowed).
Column order is free, extra columns are ignored, whitespace is
trimmed, and every malformed row fails with its line number. Score
metrics are omitted (not zero-filled) for `y_pred`-only input; in
JSON they are absent fields, in text the sections are skipped.

## Complexity

Curve sweeps are O(n · d) for d distinct scores (each threshold
rescans the data) — chosen for clarity over the O(n log n) sorted
sweep; at lab scale (thousands of rows) this is irrelevant, and the
bootstrap dominates runtime anyway. Rank AUC is O(n log n).

## Non-goals

No plotting (curve points are exported as JSON for external tools),
no BCa bootstrap, no multi-label metrics, no sample weights, and no
GitHub Actions workflow in this repository.
