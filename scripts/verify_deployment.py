"""Check committed artifacts and one prediction for every profile/model/selector.

Run from repository root: python scripts/verify_deployment.py
Uses the two fictional examples only; does not need the raw Kaggle dataset.
"""
import json
import sys
import warnings
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from src.config import MODELS_DIR, SCHEMAS, REPORTS
from src.demo_cases import get_case

def main():
    print('Runtime: scikit-learn', sklearn.__version__, '| xgboost', xgboost.__version__)
    good=0
    for profile in ('basic','clinical'):
        md_path=MODELS_DIR/profile/'metadata.json'
        if not md_path.is_file(): raise FileNotFoundError(md_path)
        md=json.loads(md_path.read_text())
        if 'SYNTHETIC TEST' in md.get('dataset_kind',''):
            raise RuntimeError('Synthetic training artifacts found; refusing public deployment')
        if md['features'] != list(SCHEMAS[profile]):
            raise RuntimeError('Feature schema mismatch: '+profile)
        df=pd.DataFrame([get_case('lower',profile)],columns=list(SCHEMAS[profile]))
        for model in ('lr','rf','xgb'):
            for selection in ('full','mi','pafs'):
                p=MODELS_DIR/profile/(model+'__'+selection+'.joblib')
                if not p.is_file():raise FileNotFoundError(p)
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter('always')
                    estimator=joblib.load(p)
                if any('InconsistentVersionWarning' in str(type(w.message)) for w in recorded):
                    print('  VERSION WARNING:', p, '- align scikit-learn with 1.9.1')
                score=float(estimator.predict_proba(df)[0,1])
                if not np.isfinite(score) or not 0<=score<=1:
                    raise ValueError(f'Invalid score from {p}: {score}')
                good+=1
                print(f'  OK {profile:8} {model:3} {selection:4} score={score:.4f}')
        if not (REPORTS/profile/'model_comparison.csv').exists():
            raise FileNotFoundError('Missing results CSV for '+profile)
    print(f'PASS: {good}/18 real-data fitted pipelines can produce fictional-example outputs.')

if __name__=='__main__':main()
