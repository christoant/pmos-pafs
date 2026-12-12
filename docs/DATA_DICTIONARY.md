# Feature schema

The executable source of truth is `src/config.py` (`SCHEMAS`, `FEATURE_LABELS`) and the raw heading mappings in `src/data/loader.py` (`ALIASES`). There are **15 basic** and **39 extended-clinical** predictors. The original file has approximately 45 columns including identifiers and `PCOS (Y/N)`.

## Domains

| Clinical research grouping | Examples | Caveat |
|---|---|---|
| Vitals and metabolic | BMI, weight/waist/hip, random blood sugar, pulse, blood pressure | Anthropometric features can be strongly correlated |
| Hormones and laboratory | FSH, LH, AMH, TSH, prolactin, hCG, Hb, vitamin D | Lab availability differs from self-report availability |
| Reproductive and ovarian | menstrual regularity, follicle counts/sizes, endometrium | Ultrasound can overlap diagnostic criteria |
| Symptoms and lifestyle | hair growth, skin darkening, acne, diet/exercise | Retrospective self-reported signs may be noisy |

The original field `Cycle length(days)` appears to refer to bleeding duration in this data workflow; it should not be assumed to mean the time between menstrual periods without source-level confirmation.

The clinical loader reports unavailable columns and excluded raw fields, rather than treating unrecognized fields as predictors. Datasets with more than five missing clinical aliases fail explicitly.
