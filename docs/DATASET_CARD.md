# Dataset card — PCOS retrospective classification

## Kottarathil PCOS (primary)

**Original source:** https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos

**Intended file:** `PCOS_data_without_infertility.xlsx`, original `Full_new` worksheet. The dataset is commonly described in publications as containing ~541 patient records. Actual cleaned rows and labels are computed when you run `scripts/eda.py`; do not copy any published counts without comparing them with the downloaded file.

**Label:** `PCOS (Y/N)` is a historical PCOS classification, not a prospective future diagnosis, new PMOS diagnosis, or independently validated risk outcome.

**Scope:** this research uses **15 non-lab variables**, only. See `docs/DATA_DICTIONARY.md` for mapping and allowed-value cautions.

**Important limitations:** small sample, possible referral/hospital selection bias, local population, unknown true data collection/labeling procedures without full documentation, symptoms overlapping with diagnostic criteria, unknown external transferability, and no true incidence/prediction timeline. Results cannot establish early detection, causal associations, or clinical utility.

**Potential leakage:** identifiers, ultrasound results and lab measurements are explicitly excluded from the self-report input whitelist. However menstrual irregularity and signs of androgen excess can still overlap with the diagnostic criteria; classification accuracy is not the same as independent diagnosis.

## PCOS 2023 (secondary)

**Original source:** https://www.kaggle.com/datasets/sahilkoli04/pcos2023

Questionnaire-style fields potentially closer to a self-report app, but labels may be self-reported and cannot be assumed equivalent to those in clinical records. A 2026 dataset-integration study reported 465 questionnaire records and partial overlap with the primary dataset; this code *does not assert* a reliable cross-dataset validation without checking the original column definitions and units.

The audit outputs `pcos2023_column_audit.csv`, `pcos2023_candidate_overlaps.csv`, and `pcos2023_audit.json`. Name matches are **not verified feature equivalence**.

**Data policy:** Raw data is not included in the distributable project. Source licensing and any patient-data usage limitations must be checked before redistribution or public deployment.
