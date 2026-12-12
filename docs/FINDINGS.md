# Findings — source-derived, exploratory

## Question: Does PAFS perform better than mutual information (MI)?

**Not consistently.** PAFS is a multi-objective method designed to balance classification with lower redundancy and representation across predefined groups. Its value should not be inferred from F1 alone. The feature-group taxonomy is researcher-designed and is **not** a validated clinical ontology.

## Experimental setup

Original Kottarathil PCOS data: 541 records, 177 positive / 364 negative. One stratified 80/20 split; 432 training / 109 held out, with 36 positives in test set. Both Basic and Clinical share the same records and original PCOS labels. Preprocessing and feature selection are fit within training folds. Scores are exploratory and not externally validated.

## Corrected primary runs (held-out)

| Profile | Classifier | Method | Input count | F1 | Recall | ROC-AUC |
|---|---|---|---:|---:|---:|---:|
| Basic | Logistic Regression | All | 15 | 0.795 | 0.806 | 0.883 |
| Basic | Logistic Regression | MI | 8 | 0.773 | 0.806 | 0.882 |
| Basic | Logistic Regression | PAFS | 8 | 0.773 | 0.806 | 0.882 |
| Basic | Random Forest | All | 15 | 0.761 | 0.750 | 0.895 |
| Basic | Random Forest | MI | 8 | 0.773 | 0.806 | 0.902 |
| Basic | Random Forest | PAFS | 8 | 0.773 | 0.806 | 0.902 |
| Basic | XGBoost | All | 15 | 0.677 | 0.611 | 0.874 |
| Basic | XGBoost | MI | 8 | 0.716 | 0.667 | 0.901 |
| Basic | XGBoost | PAFS | 8 | 0.716 | 0.667 | 0.901 |
| Clinical | Logistic Regression | All | 39 | 0.831 | 0.889 | 0.952 |
| Clinical | Logistic Regression | MI | 15 | 0.861 | 0.861 | 0.949 |
| Clinical | Logistic Regression | PAFS | 15 | 0.853 | 0.889 | 0.945 |
| Clinical | Random Forest | All | 39 | 0.873 | 0.861 | 0.944 |
| Clinical | Random Forest | MI | 15 | 0.857 | 0.833 | 0.947 |
| Clinical | Random Forest | PAFS | 15 | 0.845 | 0.833 | 0.946 |
| Clinical | XGBoost | All | 39 | **0.896** | 0.833 | **0.960** |
| Clinical | XGBoost | MI | 15 | 0.870 | 0.833 | 0.960 |
| Clinical | XGBoost | PAFS | 15 | 0.882 | 0.833 | 0.954 |

**Do not mix these corrected results with earlier pre-feature-order-fix outputs.** See `reports/{basic,clinical}/model_comparison.csv` for precise unrounded scores.

## Clinical Random Forest feature-budget experiment (train-only 5-fold CV)

| k | MI mean F1 | MI group coverage | Default PAFS mean F1 | PAFS group coverage |
|---:|---:|---:|---:|---:|
| 4 | 0.786 | 2/4 | 0.747 | 3/4 |
| 8 | 0.826 | 3/4 | 0.831 | 4/4 |
| 12 | 0.843 | 4/4 | 0.847 | 4/4 |
| 15 | 0.848 | 4/4 | 0.837 | 4/4 |

These are fold means, not new independent test scores. Domain-coverage figures describe group representation, **not clinical usefulness**.

## Coefficient sensitivity (clinical RF, k=8, train-only CV)

| Selection rule | Beta | Gamma | CV F1 | Avg. groups | Mean pairwise absolute correlation |
|---|---:|---:|---:|---:|---:|
| MI only | 0 | 0 | 0.826 | 3.0 | 0.256 |
| Default PAFS | 0.30 | 0.20 | 0.831 | 4.0 | 0.216 |
| Strong redundancy only | 0.60 | 0 | 0.850 | 3.2 | 0.199 |
| Exploratory balanced candidate | 0.60 | 0.10 | 0.846 | 4.0 | 0.188 |

The candidate was selected after inspecting the same CV folds, so its maximum CV score is subject to selection optimism. **The deployed models still use default PAFS coefficients**, not the exploratory tuned ones.

## SHAP

Post-hoc SHAP summaries are provided for Logistic Regression, Random Forest, and XGBoost in both profiles. The Clinical Random Forest PAFS model is influenced strongly by ovarian follicle counts and several symptom indicators; because some ovarian measures are closely tied to original PCOS diagnostic criteria, such importance is not evidence of early detection. LR and XGBoost SHAP plots use log-odds; RF uses probability units. SHAP explanations are model associations, not causation.

## Future work

- Repeat or nested cross-validation for coefficient and `k` robustness.
- Validate against independent compatible cohort(s); audit differences in label definitions.
- Compare clinical models without ultrasound features to reduce diagnostic-criterion overlap.
- Explore SHAP-guided PAFS only with importance computed **inside** each training fold.
- Evaluate missingness and feature-selection stability across populations.
