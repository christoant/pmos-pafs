# Streamlit User Manual

## Prerequisites

Python environment with `requirements.txt` installed and the real Kaggle Kottarathil dataset placed in `data/raw/`.

Train each profile separately:

```bash
python scripts/train_models.py --profile basic --k 8
python scripts/train_models.py --profile clinical --k 15
streamlit run app/streamlit_app.py
```

## Using the app

1. Switch **Basic** (15 self-report fields) or **Clinical** (39 eligible clinical fields). Each is a separately trained model.
2. Choose Logistic Regression, Random Forest or XGBoost, then all-features, MI, or PAFS.
3. Start from one of the **fictional** preset cases. The examples have **no true diagnostic label**. They were written by hand in `src/demo_cases.py` and are NOT a subset of any patient dataset.
4. Change values if needed. Clinical fields may be left blank if not available (the model imputes training medians; this is not clinically validated).
5. Click **Run illustrative case**. The output is an uncalibrated score for the *original PCOS* class in the source training dataset, not individual health risk. Review the selected input features and domain coverage.
6. Scroll to the comparison table for measured held-out evaluations.

## Caution

This app is for a classroom research demonstration only. It does not provide PMOS diagnosis, clinical triage, or treatment advice. Do not input real identifying patient information or use the results to make medical decisions.
