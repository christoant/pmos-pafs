# Experimental Design (clinical expansion)

## Problem and hypotheses

Original research question: can domain-aware feature selection reduce inputs while maintaining PCOS-label classification and retaining representation across PMOS-inspired feature groups?

- RQ1: Relative to 39-feature clinical baseline, how do MI and PAFS perform with 8–20 selected features?
- RQ2: Does adding a domain-coverage reward change the selected subset or diversity compared with MI-only and redundancy-only ablations?
- RQ3: Do input availability and classifier family affect performance/explanations?

## Design

- **Single primary data source**, original Kottarathil; basic and clinical contain the same individuals, not independent populations. Source labels represent PCOS.
- Fixed stratified 80/20 split, seed 42. Exact duplicate feature+label records removed before splitting. Cannot fully guarantee patient-identity independence because pseudonymous identifiers were excluded.
- For each classifier, perform train-only stratified CV with imputers and supervised selectors fitted within each fold. Never select k or PAFS coefficients using held-out results.
- Compare original-order-consistent selectors. If MI and PAFS select identical subsets, their results should match for the same classifier/seed.
- Sweep k for basic (3,4,6,8,10) and clinical (4,8,12,15,20), compare F1, recall, AUC, coverage, and fold-to-fold Jaccard stability.
- Run ablations: MI-only; MI+redundancy; MI+domain reward; MI+both (PAFS).
- Interpret models using SHAP only AFTER training. For RF tree output is probability-scale; LR and XGB are log-odds. SHAP explains fitted models; it does not prove causality or clinical salience.

## Reporting cautions

- Clinical mode includes ultrasound follicle count, ovarian size, AMH, etc., which may form part of the labeling process. Thus possible **diagnostic incorporation/target-definition overlap**, not prospective screening.
- Do not claim that clinical results independently validate early disease detection or PMOS nomenclature.
- Since prior basic results on the original held-out split were inspected, avoid framing subsequent changes as independent confirmation. A genuine external cohort is needed.
- Fictitious scenario outputs can vary widely without indicating medical outcomes; never use them as training, validation or test examples.
