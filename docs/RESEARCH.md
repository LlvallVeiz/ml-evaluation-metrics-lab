# Research notes

Why each metric in this lab exists, and the primary source behind it.
The implementation follows these definitions directly; nothing is
delegated to an ML library.

## Confusion-matrix metrics

Accuracy alone misleads under class imbalance, which is why the lab
reports the full family: precision, recall (sensitivity), specificity,
and F1 (harmonic mean of precision and recall).

- **Matthews correlation coefficient (MCC)** uses all four confusion
  cells and stays informative when classes are very unequal. Matthews
  introduced it for comparing predicted and observed binary
  classifications in biochemistry; it is the Pearson correlation
  between true and predicted binary labels.
- **Cohen's kappa** corrects observed agreement for the agreement
  expected by chance given the marginal label frequencies:
  κ = (p_o − p_e) / (1 − p_e). It generalises naturally to the
  multiclass confusion matrix, which this lab computes as well.

## ROC curves and AUC

Sweeping a decision threshold over the scores traces the ROC curve
(true positive rate vs false positive rate). Fawcett's introduction is
the standard reference for reading these curves and for the
equivalence between AUC and rank statistics.

AUC is computed two independent ways here:

1. **Trapezoidal** integration of the swept ROC points. Tied scores
   must enter the curve together (one diagonal step), otherwise the
   area depends on the arbitrary order within the tie.
2. **Rank / Mann–Whitney**: AUC = U / (n_pos · n_neg), where U comes
   from the sum of positive-class ranks with ties sharing their
   average rank. Hanley & McNeil showed this equals the probability
   that a random positive case is ranked above a random negative one
   (ties counting half).

The tests assert both methods agree on separable (1.0), reversed
(0.0), chance-level (0.5), all-tied (0.5), partially tied (0.75), and
hand-worked (0.75) examples.

## Precision–recall curves and average precision

For imbalanced problems the PR curve exposes performance on the
positive class that ROC can hide. Saito & Rehmsmeier warn that linear
(trapezoidal) interpolation between PR points is overly optimistic;
the step-wise average precision used here,

AP = Σ_n (R_n − R_{n−1}) · P_n,

matches scikit-learn's `average_precision_score` definition and the
step interpolation the paper recommends.

## Probabilistic scores

- **Log loss** (binary cross-entropy) is a strictly proper scoring
  rule: it is minimised in expectation only by reporting true
  probabilities, and it punishes confident errors without bound —
  hence clipping probabilities to [1e-15, 1−1e-15] before the log.
- **Brier score** (Brier, 1950) is the mean squared error between
  forecast probability and outcome, originally for weather forecasts;
  it decomposes into calibration and refinement parts.

## Calibration

A score is calibrated if, among cases scored ≈ p, about a fraction p
are positive. Guo et al. showed modern neural networks are often
badly miscalibrated despite high accuracy, and popularised reporting
**ECE** (count-weighted mean |fraction positive − mean predicted|
over equal-width bins) alongside reliability diagrams. This lab also
reports **MCE**, the worst single bin gap. The demo dataset makes the
point concretely: AUC 0.9172 with ECE 0.1377 — good ranking, poor
calibration.

## Threshold selection

- **Youden's J** (Youden, 1950) maximises sensitivity + specificity − 1,
  the vertical distance from the ROC diagonal; it weights both error
  types equally.
- **F1-optimal** thresholding maximises F1 instead, which ignores true
  negatives and suits positive-class-focused problems.

Both are searched over every distinct score; ties go to the lowest
threshold (highest recall), documented in `docs/DESIGN.md`.

## Bootstrap confidence intervals

A point estimate from a finite sample needs an uncertainty interval.
Efron's bootstrap resamples the data with replacement and takes
percentiles of the recomputed statistic. This lab uses the percentile
method with a hand-rolled splitmix64 PRNG so intervals are exactly
reproducible from the seed. Resamples missing a class cannot produce
an AUC and are skipped and counted. Note the percentile bootstrap is
the simplest variant — bias-corrected/accelerated (BCa) intervals are
a natural extension, not implemented here.

## References

1. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern
   Recognition Letters*, 27(8), 861–874.
   https://doi.org/10.1016/j.patrec.2005.10.010
2. Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the
   area under a receiver operating characteristic (ROC) curve.
   *Radiology*, 143(1), 29–36.
   https://doi.org/10.1148/radiology.143.1.7063747
3. Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of
   two random variables is stochastically larger than the other.
   *Annals of Mathematical Statistics*, 18(1), 50–60.
   https://doi.org/10.1214/aoms/1177730491
4. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is
   more informative than the ROC plot when evaluating binary
   classifiers on imbalanced datasets. *PLOS ONE*, 10(12), e0118432.
   https://doi.org/10.1371/journal.pone.0118432
5. Brier, G. W. (1950). Verification of forecasts expressed in terms
   of probability. *Monthly Weather Review*, 78(1), 1–3.
   https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2
6. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On
   calibration of modern neural networks. *Proceedings of ICML*,
   PMLR 70, 1321–1330.
   https://proceedings.mlr.press/v70/guo17a.html
7. Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good
   probabilities with supervised learning. *Proceedings of ICML*,
   625–632. https://doi.org/10.1145/1102351.1102430
8. Matthews, B. W. (1975). Comparison of the predicted and observed
   secondary structure of T4 phage lysozyme. *Biochimica et
   Biophysica Acta*, 405(2), 280–285.
   https://doi.org/10.1016/0005-2795(75)90109-9
9. Cohen, J. (1960). A coefficient of agreement for nominal scales.
   *Educational and Psychological Measurement*, 20(1), 37–46.
   https://doi.org/10.1177/001316446002000104
10. Youden, W. J. (1950). Index for rating diagnostic tests.
    *Cancer*, 3(1), 32–35.
    https://doi.org/10.1002/1097-0142(1950)3:1<32::AID-CNCR2820030106>3.0.CO;2-3
11. Efron, B. (1979). Bootstrap methods: another look at the
    jackknife. *Annals of Statistics*, 7(1), 1–26.
    https://doi.org/10.1214/aos/1176344552
12. Stafford, D. (2013) / Vigna, S. splitmix64 PRNG.
    https://prng.di.unimi.it/splitmix64.c
