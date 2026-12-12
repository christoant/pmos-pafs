# Fitted model artifacts

Nine `*.joblib` pipelines and `metadata.json` per profile. These are user-supplied fitted artifacts produced from the original Kottarathil PCOS research experiment; they are NOT synthetic tests. The app uses these pipelines directly, so these files must be committed to GitHub. Original raw patient rows are not distributed.

**Do not load untrusted `.joblib` files.** They may execute code on loading. These user-provided artifacts were tested with the matching project code and source-generated fictional examples.

Saved scikit-learn estimator version: **1.9.1**. Serialized XGBoost JSON version: **3.1.3**. Run `python scripts/verify_deployment.py` and align deployment dependencies to avoid version mismatch.

The `metadata.json` files deliberately omit local absolute paths; `source_file_sha256` is a dataset fingerprint, not actual patient data. Public results have not been prospectively clinically validated.
