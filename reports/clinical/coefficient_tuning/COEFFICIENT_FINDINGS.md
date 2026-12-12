# PAFS coefficient sensitivity — clinical, RF

**Training-only cross-validation; NOT independent test-set results.**

Dataset: [local path omitted] Fall 2026/DSCI 4810 - Aritificial Intelligence/Project/PMOS_PAFS_Clinical_Expansion/data/raw/PCOS_data_without_infertility.xlsx
Number of training records: 432; held-out test records: 109 (unused).
Feature budget(s): [4, 8]; 5-fold is default, actual folds: 5.
Beta grid: [0.0, 0.15, 0.3, 0.45, 0.6]
Gamma grid: [0.0, 0.1, 0.2, 0.3, 0.4]
PAFS: normalized MI minus beta * max absolute correlation to previously selected features
plus gamma * bonus for adding an as-yet-unrepresented feature domain.

The zero-zero (beta=0,gamma=0) cell is the MI-only reference (apart from ties).
Balanced-choice rule: among configurations within 0.010 absolute F1 of the highest training-CV mean,
favor higher mean feature-domain coverage, then higher F1, then lower selected-feature correlation.
This rule is a design choice, NOT evidence of statistical superiority.
Mean pairwise correlation is descriptive and differs from PAFS’s maximum-correlation penalty.
Five-fold standard deviations here describe fold-to-fold variation; no significance test is claimed.
All comparisons reuse the same training folds. The supplied held-out test split is not evaluated.

## Recommended configurations (for exploratory research)

| k | choice | beta | gamma | CV F1 | mean domains | mean pairwise correlation |
|---:|---|---:|---:|---:|---:|---:|
| 4 | best_cv_f1 | 0.00 | 0.10 | 0.807 | 2.20 | 0.399 |
| 4 | coverage_within_f1_tolerance | 0.45 | 0.10 | 0.803 | 2.40 | 0.324 |
| 8 | best_cv_f1 | 0.60 | 0.00 | 0.850 | 3.20 | 0.199 |
| 8 | coverage_within_f1_tolerance | 0.60 | 0.10 | 0.846 | 4.00 | 0.188 |

## Interpretation notes
- Report any difference from the originally fixed coefficients (beta=.30, gamma=.20).
- Identify settings that increase group coverage without substantially lowering validation F1.
- Compare selected features and coefficient stability, not just the maximum F1 cell.
- Higher clinical F1 may reflect diagnostic/ultrasound predictors; it is not validated early PMOS prediction.
- A tuned result is exploratory until evaluated on new data or a properly protected test set.
