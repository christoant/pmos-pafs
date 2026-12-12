# Project manifest — PAFS Streamlit GitHub release

- **App:** root `streamlit_app.py` (Cloud entrypoint), `app/streamlit_app.py` (Basic/Clinical questionnaire and model selection).
- **Python runtime:** 3.13, `scikit-learn==1.9.1`, `xgboost==3.1.3`; minimal app requirements in `requirements.txt`.
- **Training code:** `src/config.py`, `src/demo_cases.py`, `src/data/loader.py`, `src/models/{selectors,pipelines}.py`, `scripts/`.
- **Trained models:** 18 real-data fitted `.joblib` pipelines + metadata in `models/basic` and `models/clinical`.
- **Research outputs:** corrected basic/clinical comparison CSVs, k sweeps, coefficient-tuning data, SHAP and original figures in `reports/`. Figures are unchanged from the user's exports.
- **Sample cases:** `data/examples/` contains fictional, diagnosis-free profiles used for demonstrations only.
- **Documentation:** main README, research papers' context and method docs, findings, data card, user manual, deployment guide.
- **Tests:** `tests/test_pipeline.py`, `scripts/verify_deployment.py`.
- **Intentionally excluded:** original patient-row dataset, local virtual environments, private configuration and original Mac file paths.

Model smoke tests verified predictions from all 18 actual archived artifacts with the supplied code. The tests used a different scikit-learn runtime than the training build; deployment dependencies pin the original trained version to avoid compatibility warnings. The full Streamlit web UI still needs testing on Streamlit Community Cloud after upload.
