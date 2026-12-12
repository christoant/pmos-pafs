# Before pushing to the existing GitHub repo

- [ ] Unzip and copy the **contents of `pmos-pafs/`**, not the containing directory, into the repo root.
- [ ] Replace the blank template `streamlit_app.py` with this project's file.
- [ ] Delete old `uv.lock` and `pyproject.toml` from the starter template.
- [ ] Confirm both `models/basic/` and `models/clinical/` contain 9 `.joblib` files and `metadata.json`.
- [ ] Confirm `reports/basic/model_comparison.csv` and `reports/clinical/model_comparison.csv` exist.
- [ ] `python scripts/verify_deployment.py` reports 18/18 predictions.
- [ ] In Streamlit Cloud, set repo `christoant/pmos-pafs`, branch `main`, entrypoint `streamlit_app.py`, Python `3.13`.
- [ ] Check Basic and Clinical presets, all three classifiers, and feature-selection methods in deployed app.
- [ ] Do not publish your local virtual environment or raw data; avoid using real personal health information in this research demonstration.
