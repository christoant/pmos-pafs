"""All fixtures synthetic; these tests do not produce publishable clinical results."""
import json,subprocess,sys
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.config import SCHEMAS
from src.data.loader import ALIASES,load_primary
from src.models.pipelines import build_pipeline
from src.models.selectors import PAFSSelector,MutualInformationSelector
from src.demo_cases import get_case

def synthetic_primary(path,n=145):
    rng=np.random.default_rng(99)
    symptoms={col:rng.integers(0,2,size=n) for col in ('weight_gain','hair_growth','skin_darkening','hair_loss','pimples','fast_food','regular_exercise')}
    age=rng.integers(20,45,n);height=rng.uniform(145,179,n);weight=rng.uniform(43,99,n)
    cycle=rng.integers(0,2,n)
    logits=-2+1.4*symptoms['hair_growth']+1.1*cycle+.7*symptoms['weight_gain']
    y=rng.binomial(1,1/(1+np.exp(-logits)))
    raw={}
    all_features=list(SCHEMAS['clinical'])
    for feature in all_features:
        if feature=='age_years':v=age
        elif feature=='height_cm':v=height
        elif feature=='weight_kg':v=weight
        elif feature=='bmi':v=weight/(height/100)**2
        elif feature=='cycle_irregular':v=np.where(cycle==1,4,2)
        elif feature=='cycle_length_days':v=rng.integers(3,8,n)
        elif feature in symptoms:v=symptoms[feature]
        elif feature=='pregnant':v=np.zeros(n)
        elif feature in {'abortions','follicle_left','follicle_right'}:v=rng.integers(0,12,n)
        else:v=rng.uniform(1,12,n)
        raw[ALIASES[feature][0]]=v
    raw[ALIASES['pcos_label'][0]]=y
    pd.DataFrame(raw).to_csv(path,index=False)

def test_loader_has_different_profiles(tmp_path):
    p=tmp_path/'PCOS_data_without_infertility.csv';synthetic_primary(p)
    basic,mb=load_primary(p,'basic');clinical,mc=load_primary(p,'clinical')
    assert len(SCHEMAS['basic'])==15
    assert len(SCHEMAS['clinical'])>30
    assert len(clinical)==len(basic)
    assert 'follicle_left' in clinical.columns
    assert 'follicle_left' not in basic.columns
    assert 'pcos_label' in clinical.columns
    assert mc['unavailable_features']==[]

def test_pafs_index_order_identical_subset_mi():
    fields=tuple(SCHEMAS['basic']);domains=tuple(SCHEMAS['basic'].values())
    rng=np.random.default_rng(33);X=rng.normal(size=(70,len(fields)));y=rng.integers(0,2,70)
    selector=PAFSSelector(k=8,feature_names=fields,domains=domains).fit(X,y)
    assert list(selector.get_support())==sorted(selector.get_support())
    assert len(selector.get_support())==8
    assert selector.transform(X).shape==(70,8)
    mi=MutualInformationSelector(k=8).fit(X,y)
    assert list(mi.get_support())==sorted(mi.get_support())

def test_model_pipelines_construct():
    for profile in SCHEMAS:
        for model in ('lr','rf','xgb'):
            for method in ('full','mi','pafs'):
                pipe=build_pipeline(model,method,profile=profile,k=8)
                assert pipe.named_steps['imputer']

def test_fictional_cases_are_diagnosis_free():
    for profile in SCHEMAS:
        for kind in ('lower','higher'):
            case=get_case(kind,profile)
            assert set(case)==set(SCHEMAS[profile])
            assert 'pcos_label' not in case
            assert all(np.isfinite(x) for x in case.values())

def test_integrated_train_both_profiles(tmp_path):
    fixture=tmp_path/'PCOS_data_without_infertility.csv';synthetic_primary(fixture)
    out=tmp_path/'output'
    for profile in SCHEMAS:
        cmd=[sys.executable,str(ROOT/'scripts/train_models.py'),'--profile',profile,'--k','8',
             '--data-path',str(fixture),'--output-dir',str(out),'--cv','3','--smoke-test']
        subprocess.run(cmd,cwd=ROOT,check=True,timeout=180)
        table=pd.read_csv(out/f'reports/{profile}/model_comparison.csv')
        assert len(table)==9
        assert (out/f'models/{profile}/xgb__pafs.joblib').exists()
        m=json.loads((out/f'models/{profile}/metadata.json').read_text())
        assert 'SYNTHETIC' in m['dataset_kind']
        assert m['profile']==profile
