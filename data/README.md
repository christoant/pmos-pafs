# Data provenance

**Primary:** Prasoon Kottarathil, *Polycystic Ovary Syndrome (PCOS)*, Kaggle. https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos

Place downloaded **original `PCOS_data_without_infertility.xlsx`** in `data/raw`. `read_any` prioritizes sheet `Full_new` when present. Some distributor mirrors have different column headings; the audit lists available and missing variables.

**Secondary:** PCOS 2023 questionnaire, https://www.kaggle.com/datasets/sahilkoli04/pcos2023 — **audited but never automatically merged**. It has different variable definitions and an independently assessed label-quality question.

**Fictional examples:** `data/examples/*.csv`. Two manually constructed scenarios for app testing, WITHOUT ground-truth PCOS/PMOS diagnosis. `src/demo_cases.py` defines them; they are never loaded by model training code.

**Exclusions:** Serial/patient IDs, encoded blood group, marriage-duration column, PCOS target (from predictors), and any unmatched raw fields. These exclusions are visible in `reports/clinical/clinical_schema_audit.json`. The clinical mode has 39 selected candidate variables rather than every source column. Some pregnancy-history/ultrasound inputs may be sensitive or overlap diagnostic criteria, so their predictive value must be interpreted cautiously.

`data/raw/` is excluded from version control, as are fitted models and records. Public-source licensing/provenance should be reviewed before distribution. Source labels remain **PCOS**, not a new clinically validated PMOS outcome.

## Public GitHub release note

`data/raw/` and `data/processed/` are intentionally empty. Public GitHub contains only aggregated experiment figures/metrics, fitted models, and wholly **fictional** demonstration cases. Do not commit original row-level health data or real patient input values.
