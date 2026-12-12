# Start here — deployable PAFS repository

This release includes **18 fitted real-data pipelines** across Basic (15 eligible features) and Clinical (39 eligible features) modes, the corrected research code, aggregated experiment results and unchanged program-generated figures. The original row-level PCOS spreadsheet is deliberately excluded.

## To deploy without retraining

1. Unzip `pmos-pafs-streamlit-github-ready.zip`.
2. Copy the **contents** of `pmos-pafs/` into the root of your GitHub repository.
3. Delete the old Streamlit blank-template `uv.lock` and `pyproject.toml`; overwrite the root `streamlit_app.py` with this release's launcher.
4. Confirm `models/basic/` and `models/clinical/` each contain nine `*.joblib` files and `metadata.json`.
5. Set Streamlit Community Cloud main file to `streamlit_app.py`, branch `main`, and Python version **3.13**.

Full instructions: [docs/STREAMLIT_DEPLOYMENT.md](docs/STREAMLIT_DEPLOYMENT.md).

## Local smoke test

```bash
python -m pip install -r requirements.txt
python scripts/verify_deployment.py
streamlit run streamlit_app.py
```

## Optional: reproduce research

First install the heavier research requirements and download the original dataset (not needed for the hosted app):

```bash
python -m pip install -r requirements-research.txt
python scripts/download_data.py
python scripts/audit_clinical.py
python scripts/train_models.py --profile basic --k 8
python scripts/train_models.py --profile clinical --k 15
python scripts/explain_shap.py --profile basic
python scripts/explain_shap.py --profile clinical
```

**Ethics:** Research-only PCOS-label predictions, not validated PMOS diagnosis or patient care. Fictional example inputs have no ground-truth labels.
