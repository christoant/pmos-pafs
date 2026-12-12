"""PCOS 2023 independent dataset audit; no silent merge or invented mapping.

Only outputs schema, labels, missingness and automatic candidates for manual review.
Column-name similarity is not enough to establish equivalent survey questions.
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.config import DATA_RAW, REPORTS
from src.data.loader import ALIASES, key, read_any


def audit(path=None, report_dir=None):
    """Record transparent secondary-dataset provenance and uncertain variable overlap."""
    if path is None:
        candidates = list(DATA_RAW.glob("*2023*.csv")) + list(DATA_RAW.glob("*2023*.xlsx"))
        if not candidates:
            print("PCOS 2023 not present. Download from https://www.kaggle.com/datasets/sahilkoli04/pcos2023")
            return None
        path = candidates[0]
    path = Path(path)
    df = read_any(path)
    out = Path(report_dir) if report_dir else REPORTS
    out.mkdir(parents=True, exist_ok=True)
    audit_df = pd.DataFrame({"original_column": df.columns,
                             "normalized_column": [key(x) for x in df.columns],
                             "dtype": [str(dtype) for dtype in df.dtypes],
                             "missing": [df[c].isna().sum() for c in df.columns],
                             "unique": [df[c].nunique(dropna=True) for c in df.columns]})
    audit_df.to_csv(out / "pcos2023_column_audit.csv", index=False)
    targets = [str(c) for c in df.columns if "pcos" in key(c) or "diagnos" in key(c)]
    candidates = []
    for standardized, names in ALIASES.items():
        for col in df.columns:
            if key(col) in {key(n) for n in names}:
                candidates.append({"primary_feature": standardized, "secondary_column": str(col),
                                   "status": "NAME MATCH ONLY; manually check definition, unit, label validity"})
    pd.DataFrame(candidates, columns=["primary_feature", "secondary_column", "status"]).to_csv(
        out / "pcos2023_candidate_overlaps.csv", index=False)
    profile = {"path": str(path), "n_rows": len(df), "n_columns": len(df.columns),
               "exact_duplicate_rows": int(df.duplicated().sum()),
               "potential_target_columns": targets,
               "potential_target_distributions": {c: df[c].astype(str).value_counts(dropna=False).head(20).to_dict() for c in targets},
               "candidate_matching_feature_names": len(candidates),
               "caution": "Questionnaire labels and collection methods require verification; NO external validation conducted."}
    (out / "pcos2023_audit.json").write_text(json.dumps(profile, indent=2, default=str))
    print(f"Secondary dataset: {len(df)} records, {len(df.columns)} columns, {len(targets)} possible target(s)")
    print("Saved schema and candidate overlap; NO label-compatible merge was attempted.")
    return profile


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", type=Path, default=None)
    p.add_argument("--report-dir", type=Path, default=None)
    opts = p.parse_args()
    audit(opts.data_path, opts.report_dir)
