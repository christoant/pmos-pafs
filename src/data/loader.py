"""Load the original Kottarathil spreadsheet using strict source-heading aliases.

Labels are the ORIGINAL PCOS status, never a newly verified PMOS diagnosis.
No sample/test/generated case is used for training.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from ..config import DATA_RAW, TARGET, SCHEMAS, BINARY

def key(value):
    return re.sub(r'[^a-z0-9]+', '', str(value).lower())

ALIASES = {
 'pcos_label':['PCOS (Y/N)','PCOS(Y/N)','PCOS'],
 'age_years':['Age (yrs)', 'Age'], 'weight_kg':['Weight (Kg)','Weight (kg)'],
 'height_cm':['Height(Cm)','Height (cm)'], 'bmi':['BMI'],
 'waist_in':['Waist(inch)','Waist (inch)'], 'hip_in':['Hip(inch)','Hip (inch)'],
 'cycle_irregular':['Cycle(R/I)','Cycle (R/I)','Cycle(R / I)'],
 'cycle_length_days':['Cycle length(days)','Cycle length (days)'],
 'weight_gain':['Weight gain(Y/N)','Weight Gain (Y/N)'],
 'hair_growth':['hair growth(Y/N)','Hair Growth(Y/N)'],
 'skin_darkening':['Skin darkening (Y/N)','Skin Darkening (Y/N)'],
 'hair_loss':['Hair loss(Y/N)','Hair Loss (Y/N)'],
 'pimples':['Pimples(Y/N)','Pimples (Y/N)'],
 'fast_food':['Fast food (Y/N)','Fast Food (Y/N)'],
 'regular_exercise':['Reg.Exercise(Y/N)','Reg Exercise (Y/N)','Reg.Exercise (Y/N)'],
 'pulse_bpm':['Pulse rate(bpm)','Pulse rate (bpm)'],
 'respiratory_rate':['RR (breaths/min)','RR(breaths/min)'],
 'hemoglobin':['Hb(g/dl)','Hb (g/dl)'],
 'pregnant':['Pregnant(Y/N)','Pregnant (Y/N)'],
 'abortions':['No. of aborptions','No. of abortions'],
 'hcg1':['I   beta-HCG(mIU/mL)','I beta-HCG(mIU/mL)','I beta HCG (mIU/mL)'],
 'hcg2':['II    beta-HCG(mIU/mL)','II beta-HCG(mIU/mL)'],
 'fsh':['FSH(mIU/mL)','FSH (mIU/mL)'],
 'lh':['LH(mIU/mL)','LH (mIU/mL)'], 'fsh_lh_ratio':['FSH/LH'],
 'waist_hip_ratio':['Waist:Hip Ratio','Waist/Hip Ratio'],
 'tsh':['TSH (mIU/L)','TSH(mIU/L)'], 'amh':['AMH(ng/mL)','AMH (ng/mL)'],
 'prolactin':['PRL(ng/mL)','PRL (ng/mL)'],
 'vitamin_d3':['Vit D3 (ng/mL)','Vit D3(ng/mL)'],
 'progesterone':['PRG(ng/mL)','PRG (ng/mL)'],
 'random_blood_sugar':['RBS(mg/dl)','RBS (mg/dl)'],
 'systolic_bp':['BP _Systolic (mmHg)','BP_Systolic (mmHg)'],
 'diastolic_bp':['BP _Diastolic (mmHg)','BP_Diastolic (mmHg)'],
 'follicle_left':['Follicle No. (L)','Follicle No.(L)','Follicle No (L)'],
 'follicle_right':['Follicle No. (R)','Follicle No.(R)','Follicle No (R)'],
 'follicle_size_left':['Avg. F size (L) (mm)','Avg. F size (L)(mm)','F size (L) (mm)'],
 'follicle_size_right':['Avg. F size (R) (mm)','Avg. F size (R)(mm)','F size (R) (mm)'],
 'endometrium_mm':['Endometrium (mm)','Endometrium(mm)'],
}

def find_primary_file():
    candidates = []
    for pat in ('*without*infertility*.xlsx','*without*infertility*.csv','*pcos*.xlsx','*pcos*.csv','*PCOS*.csv'):
        candidates += list(DATA_RAW.glob(pat))
    candidates = [p for p in dict.fromkeys(candidates) if '2023' not in p.name.lower() and 'secondary' not in p.name.lower()]
    if not candidates:
        raise FileNotFoundError(f'Kottarathil dataset not found under {DATA_RAW}. Download it using scripts/download_data.py')
    return candidates[0]

def read_any(path):
    path = Path(path)
    if path.suffix.lower() in {'.xlsx','.xls'}:
        wb = pd.ExcelFile(path)
        sheet = 'Full_new' if 'Full_new' in wb.sheet_names else wb.sheet_names[0]
        frame = pd.read_excel(path, sheet_name=sheet, na_values=['#NAME?','#DIV/0!','-','NA'])
    else:
        frame = pd.read_csv(path, encoding='utf-8-sig', na_values=['#NAME?','#DIV/0!','-','NA'])
    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.loc[:, ~frame.columns.str.startswith('Unnamed')]
    return frame

def _binary(series):
    s = series.astype(str).str.strip().str.lower()
    n = pd.to_numeric(s.replace({'yes':'1','no':'0','y':'1','n':'0','true':'1','false':'0'}),errors='coerce')
    return n.where(n.isin([0,1]))

def load_primary(path=None, profile='basic'):
    if profile not in SCHEMAS:
        raise ValueError(f'Unknown input profile: {profile}')
    path = Path(path) if path else find_primary_file()
    raw = read_any(path)
    lookup = {key(c):c for c in raw.columns}
    all_features = list(SCHEMAS['clinical'])
    resolved = {}
    for col in [TARGET] + all_features:
        found = next((lookup[key(a)] for a in ALIASES[col] if key(a) in lookup), None)
        if found is not None:
            resolved[col] = found
    if TARGET not in resolved:
        raise ValueError('No PCOS (Y/N) target detected; verify original dataset')
    if profile == 'clinical':
        missing = sorted(set(all_features)-set(resolved))
        # Catch wrong datasets, unsupported spreadsheet versions, and silent incomplete clinical modes.
        if len(missing) > 5:
            raise ValueError(f'Too many absent clinical inputs ({len(missing)}): {missing}. Original columns: {list(raw.columns)}')
    features = list(SCHEMAS[profile])
    out = pd.DataFrame(index=raw.index)
    for col in features+[TARGET]:
        out[col] = raw[resolved[col]] if col in resolved else np.nan
        if col == 'cycle_irregular':
            v = pd.to_numeric(out[col],errors='coerce')
            out[col] = v.map({2:0,4:1}) # Original labels: 2 regular, 4 irregular
        elif col in BINARY or col == TARGET:
            out[col] = _binary(out[col])
        else:
            out[col] = pd.to_numeric(out[col],errors='coerce')
    if 'bmi' in out:
        valid = (out.weight_kg > 0) & (out.height_cm > 0)
        derived = out.weight_kg/((out.height_cm/100)**2)
        out['bmi'] = out['bmi'].fillna(derived.where(valid))
    if 'waist_hip_ratio' in out:
        ratio = out.waist_in/out.hip_in.replace({0:np.nan})
        out['waist_hip_ratio'] = out['waist_hip_ratio'].fillna(ratio)
    for name in features:
        if name not in BINARY and name not in {'age_years','pregnant'}:
            out.loc[out[name]<0, name]=np.nan
    for name in ['age_years','weight_kg','height_cm','bmi','hip_in','waist_in']:
        if name in out:
            out.loc[out[name]<=0,name]=np.nan
    out = out.loc[out[TARGET].isin([0,1])].copy()
    out[TARGET] = out[TARGET].astype(int)
    before = len(out)
    # Remove exact identical feature+label rows before splitting; these are not unique individuals.
    out = out.drop_duplicates(subset=features+[TARGET]).reset_index(drop=True)
    return out, {
        'source_path':str(path), 'raw_rows':len(raw), 'valid_rows':len(out),
        'duplicate_rows_removed':before-len(out),
        'available_features':[f for f in features if f in resolved],
        'unavailable_features':[f for f in features if f not in resolved],
        'excluded_original_columns':[c for c in raw.columns if c not in set(resolved.values())],
        'raw_columns':list(raw.columns), 'profile':profile,
    }
