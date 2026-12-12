"""Download *original* Kaggle datasets; preserves upstream provenance.

Requires network connection; kagglehub may prompt you to sign in if necessary.
Manual download is also supported (see README).
"""
import argparse
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_RAW

DATASETS = {
    "primary": "prasoonkottarathil/polycystic-ovary-syndrome-pcos",
    "secondary": "sahilkoli04/pcos2023",
}


def fetch(name):
    import kagglehub
    print(f"Fetching official Kaggle dataset: {DATASETS[name]}")
    dest = Path(kagglehub.dataset_download(DATASETS[name]))
    files = [p for p in dest.rglob("*") if p.suffix.lower() in {".csv", ".xlsx"}]
    if name == "primary":
        files = [p for p in files if "without" in p.stem.lower() and "infertility" in p.stem.lower()]
    if not files:
        raise RuntimeError(f"Expected dataset file not found in {dest}. Files: {[p.name for p in dest.rglob('*') if p.is_file()]}")
    files.sort(key=lambda p: (p.suffix.lower() != ".xlsx", -p.stat().st_size))
    src = files[0]
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    target_name = f"PCOS_2023{src.suffix}" if name == "secondary" else f"PCOS_data_without_infertility{src.suffix}"
    target = DATA_RAW / target_name
    shutil.copy2(src, target)
    print(f"Saved {target}, {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", action="store_true")
    parser.add_argument("--secondary", action="store_true")
    args = parser.parse_args()
    selected = [name for name in DATASETS if getattr(args, name)] or ["primary", "secondary"]
    for name in selected:
        try:
            fetch(name)
        except Exception as exc:
            print(f"FAILED for {name}: {exc}")
            print("Manual alternative: download from the Kaggle URL in README and put the original file in data/raw/.")
            if name == "primary":
                sys.exit(2)
