# Class presentation — December 7 (planning outline)

1. **Title, motivation:** PMOS name emphasizes endocrine/metabolic/ovarian dimensions; original data still has PCOS labels. Aim is *feature-selection methodology*, not patient diagnosis.
2. **Research problem:** can PAFS reduce input requirements while maintaining F1/recall/AUC and diverse feature representation?
3. **Dataset and cohorts:** Kottarathil 541 records (verify current rows), basic 15 predictors, clinical 39 predictors, original 45 columns with exclusions. Both profiles share the same patient records.
4. **Method:** train/test split, in-fold imputation and selection, classifiers LR/RF/XGB, PAFS formula with importance/redundancy/domain bonus.
5. **Feature-budget experiment:** CV-only k=3/4/6/8/10 basic; k=4/8/12/15/20 clinical; ablations with/without domain/redundancy.
6. **Measured results:** copy ONLY from real `reports/basic/model_comparison.csv` and `reports/clinical/model_comparison.csv`. Do not include synthetic smoke-test numbers.
7. **XAI:** RF and other classifier SHAP summary; note units, difference between predictive associations and medical causality.
8. **Demo:** choose basic/clinical, fictional symptom profiles, show raw score and retained features. No claim of clinical utility.
9. **Limitations/future work:** one source, small N, regional bias, ultrasound/diagnostic-overlap, stability, external data and prospective evaluation, SHAP-guided selection future.
