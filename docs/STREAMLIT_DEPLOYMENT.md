# Publish the working PAFS app on Streamlit Community Cloud

The app has **two input modes** (Basic and Clinical) and **18 real-data trained pipelines**. Its output is a research demonstration, **not a diagnosis or a medical probability**.

## 1. Upload this repository to GitHub

Existing GitHub repo: <https://github.com/christoant/pmos-pafs>

- Extract `pmos-pafs-streamlit-github-ready.zip`.
- Copy the **contents of the `pmos-pafs/` folder** into the root of your existing GitHub repository. Do not accidentally nest a second `pmos-pafs/` directory inside the repository.
- **Delete the old blank-template `uv.lock` and `pyproject.toml`**. Streamlit prioritizes `uv.lock` over `requirements.txt`. Delete or replace the old starter `streamlit_app.py`; this package has the correct root entrypoint.
- Keep the existing GitHub `LICENSE` if you wish. `requirements.txt` should be the only runtime dependency declaration.
- Confirm all 18 `models/basic/*.joblib` and `models/clinical/*.joblib` files are present on GitHub, plus `metadata.json` in both folders.
- Commit `README.md`, `src/`, `app/`, `scripts/`, `docs/`, `data/examples/`, `reports/`, the model artifacts, and `.gitignore`.
- **Do not upload** `data/raw/`, `data/processed/`, `pmospafs/`, `.venv/`, `.env`, or actual patient inputs. Uploaded artifacts and aggregated charts in this archive do not include individual records.

A safe terminal workflow from your Mac (inside the CLONED git repository root) is:

```bash
# Copy files from the extracted package, preserving .git in your clone.
rsync -av --exclude='.git/' /path/to/extracted/pmos-pafs/ ./
rm -f uv.lock pyproject.toml  # remove unused Streamlit blank-template dependency files
git add -A
git status
git commit -m "Publish PAFS research app and trained model artifacts"
git push origin main
```

## 2. Deploy

1. Open <https://share.streamlit.io/> and create a new app, or update your existing deployment.
2. Set **Repository** to `christoant/pmos-pafs` and branch to `main`.
3. Set **Main file path** to **`streamlit_app.py`** (root-level launcher).
4. In advanced settings, choose **Python 3.13** to match `.python-version` and the saved-model test environment.
5. Deploy. The app loads models directly from the repository; it does **not** need Kaggle access or training in the cloud.

Streamlit documentation: <https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization> and <https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies>.

## 3. Diagnose issues

Before pushing, from repo root run:

```bash
python -m pip install -r requirements.txt
python scripts/verify_deployment.py
streamlit run streamlit_app.py
```

**Missing `.joblib`**: GitHub omitted the model artifacts; check `.gitignore` and `models/`.

**App still shows blank Streamlit template**: the old root `streamlit_app.py` was not replaced or Streamlit deploy path points to the wrong entrypoint.

**Packages installed but model load fails**: use Python 3.13 and `scikit-learn==1.9.1`, `xgboost==3.1.3`. Existing model artifacts were built in this library generation; mismatching versions can break deserialization. Do not suppress compatibility errors by changing model predictions.

**Deployment still uses uv**: remove old `uv.lock`, `pyproject.toml` from the GitHub repository. Commit the deletions.

**Privacy and safety**: Do not enter personal medical data. Fictional presets have no ground-truth labels; raw scores are not calibrated probabilities and should never be used for clinical decisions.
