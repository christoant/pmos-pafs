# PAFS methodology and limitations

**Selected budget:** `k` is the number of original input columns selected. The *full* baseline ignores k. The default initial budgets are 8/15 (basic) and 15/39 (clinical), not scientifically optimized.

**PAFS:** `score(j) = MI(j,y) − beta × max_abs_correlation(j, selected) + gamma × is_new_group(j)`. `beta=0.30`, `gamma=0.20` initially. Each step greedily chooses the highest-scoring feature, recording the scoring components in `pafs_selection_history.csv`. MI is normalized from train labels. Selection transforms columns back into original schema order.

**Controls:** Full inputs; pure MI; optional correlation-only; ablations with beta=0 or gamma=0. For any fixed train fold, the same selected subset and original feature order must lead to identical fitted results across MI and PAFS (given identical model seed), even if the selection histories differ.

**Validation:** Fixed stratified 80/20 holdout + train-only 5-fold CV. Imputation, feature selection and standardization are pipeline steps fitted within each training fold. `sweep_k_cv.py` uses TRAIN ONLY, and never exports individual patient rows. Prior held-out results have already been inspected, so do not call retuned results newly independent confirmation.

**Post-hoc XAI:** SHAP is not part of current selection. It illustrates fitted classifier dependence. RF plots use probability-scale contributions; LR/XGBoost use log-odds. Explanations neither validate medical significance nor imply causality.

**Limitation:** Clinical-input models can exploit signals already used in defining the dataset's PCOS labels, especially ultrasound findings. They cannot be presented as early risk screening validated by real-world PMOS outcomes. Fictional app cases have no ground-truth diagnoses and cannot be used to calculate accuracy, recall, or any research metric.
