"""EDA: class balance, missingness, feature groups, distributions and correlations."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.config import REPORTS, FEATURES, FEATURE_DOMAINS, TARGET
from src.data.loader import load_primary


def main(data_path=None, report_dir=None, test_only=False):
    """Profile the original data without exporting patient-level cleaned records."""
    out = Path(report_dir) if report_dir else REPORTS
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    df, provenance = load_primary(data_path)
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    counts.rename(index={0: "Original non-PCOS label", 1: "Original PCOS-positive label"}).to_csv(out / "class_counts.csv")
    features = pd.DataFrame({
        "feature": FEATURES,
        "domain": [FEATURE_DOMAINS[f] for f in FEATURES],
        "missing_count": [int(df[f].isna().sum()) for f in FEATURES],
        "missing_percent": [100 * df[f].isna().mean() for f in FEATURES],
        "unique_values": [df[f].nunique(dropna=True) for f in FEATURES],
        "mean": [df[f].mean() for f in FEATURES],
        "std": [df[f].std() for f in FEATURES],
    })
    features.to_csv(out / "feature_audit.csv", index=False)
    audit = {"rows": len(df), "pcos_positive": int(counts[1]), "pcos_negative": int(counts[0]),
             "dataset_kind": "SYNTHETIC TEST FIXTURE - NOT RESEARCH" if test_only else "ORIGINAL DATASET",
             **provenance}
    (out / "data_profile.json").write_text(json.dumps(audit, indent=2, default=str))
    fig, ax = plt.subplots(figsize=(5.7, 4))
    ax.bar(["Original non-PCOS", "Original PCOS-positive"], counts.values)
    ax.set(ylabel="Records", title="Original dataset target label distribution")
    for idx, val in enumerate(counts.values):
        ax.annotate(str(val), (idx, val), xytext=(0, 4), textcoords="offset points", ha="center")
    fig.tight_layout()
    fig.savefig(figdir / "01_class_distribution.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, col in zip(axes, ("age_years", "bmi")):
        for label in (0, 1):
            ax.hist(df.loc[df[TARGET] == label, col].dropna(), bins=15, alpha=0.65,
                    label="PCOS label" if label == 1 else "No PCOS label")
        ax.set(title=col.replace("_", " ").title(), ylabel="Records")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "02_age_bmi.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sorted_features = features.sort_values("missing_percent")
    ax.barh(sorted_features["feature"], sorted_features["missing_percent"])
    ax.set(xlabel="Missing (%)", title="Missingness: only eligible self-reported features")
    fig.tight_layout()
    fig.savefig(figdir / "03_missingness.png", dpi=170)
    plt.close(fig)

    corr = df[FEATURES + [TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9.2, 8))
    m = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)), labels=corr.columns, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(corr.columns)), labels=corr.columns, fontsize=7)
    ax.set_title("Pearson correlations (exploratory; not causal)")
    fig.colorbar(m, ax=ax, fraction=0.035)
    fig.tight_layout()
    fig.savefig(figdir / "04_correlations.png", dpi=170)
    plt.close(fig)
    print(f"EDA complete: n={len(df)}, positive={counts[1]}, negative={counts[0]}")
    print("Saved figures + class_counts.csv + feature_audit.csv; no patient-level records exported.")
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", type=Path, default=None)
    p.add_argument("--report-dir", type=Path, default=None)
    p.add_argument("--smoke-test", action="store_true")
    a = p.parse_args()
    main(a.data_path, a.report_dir, a.smoke_test)
