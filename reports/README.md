# Experimental reports

Aggregated results from the user's corrected training runs. Original program-generated PNG figures are included **unchanged** (no darkening, recoloring, or alterations).

- `basic/`: trained on 15 self-report-friendly eligible inputs.
- `clinical/`: trained on 39 eligible inputs including ultrasound and lab values.
- `clinical/coefficient_tuning/`: exploratory Random Forest grid for k=4,8 on training CV only.
- `clinical/coefficient_tuning_lr/`: exploratory Logistic Regression grid for k=8.

`model_comparison.csv` test metrics originate from the original fixed held-out test split. Grid and k-sweep files reflect **training-only** cross-validation. Files are aggregated and feature-level, with no individual patient records.
