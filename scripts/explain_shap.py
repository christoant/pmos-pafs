"""Post-hoc SHAP for ALL 3 classifiers × 3 selection methods × both profiles.

RF TreeExplainer: probability-output SHAP. XGB TreeExplainer and LR LinearExplainer:
raw-margin/log-odds SHAP, so do NOT directly compare attribution magnitudes.
SHAP is explanatory only: the current PAFS feature selector uses MI, NOT SHAP.

Examples:
 python scripts/explain_shap.py --profile basic
 python scripts/explain_shap.py --profile clinical --models rf xgb lr
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from src.config import SCHEMAS,MODELS_DIR,REPORTS,SEED,TARGET
from src.data.loader import load_primary
from src.demo_cases import get_case

def unpack_shap(explainer,Z):
    vals=explainer.shap_values(Z)
    if isinstance(vals,list):
        vals=np.asarray(vals[1] if len(vals)>1 else vals[0])
    else:
        vals=np.asarray(vals)
        if vals.ndim==3: vals=vals[:,:,1]
    expected=np.asarray(explainer.expected_value).reshape(-1)
    base=float(expected[1] if len(expected)>1 else expected[0])
    if vals.shape!=Z.shape:
        raise ValueError(f'SHAP output shape {vals.shape}, transformed shape {Z.shape}')
    return vals,base

def explain(profile='basic',models=('lr','rf','xgb'),methods=('full','mi','pafs'),
            sample_size=100,data_path=None,output_dir=None,local_kind='higher'):
    import shap
    features=list(SCHEMAS[profile]);domains=SCHEMAS[profile]
    root=Path(output_dir) if output_dir else None
    models_dir=(root/'models' if root else MODELS_DIR)/profile
    reports=(root/'reports' if root else REPORTS)/profile
    out=reports/'figures'/'xai';out.mkdir(parents=True,exist_ok=True)
    df,_=load_primary(data_path,profile=profile)
    X=df[features];y=df[TARGET]
    Xt,Xv,yt,yv=train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
    for model in models:
        for method in methods:
            path=models_dir/f'{model}__{method}.joblib'
            if not path.exists():
                print('SKIP missing model:',path);continue
            pipe=joblib.load(path)
            selector=pipe.named_steps['selector']
            names=features if method=='full' else [features[i] for i in selector.get_support()]
            data=Xv.iloc[:sample_size].copy()
            z=np.asarray(pipe[:-1].transform(data),dtype=float)
            background=np.asarray(pipe[:-1].transform(Xt.iloc[:min(80,len(Xt))]),dtype=float)
            classifier=pipe.named_steps['classifier']
            if model=='lr':
                explainer=shap.LinearExplainer(classifier,background)
                unit='log-odds'
            else:
                explainer=shap.TreeExplainer(classifier)
                unit='probability' if model=='rf' else 'log-odds'
            vals,base=unpack_shap(explainer,z)
            means=np.mean(np.abs(vals),axis=0)
            table=pd.DataFrame({'feature':names,'domain':[domains[x] for x in names],
                                'mean_abs_shap':means,'shap_output_units':unit})
            table.sort_values('mean_abs_shap',ascending=False).to_csv(out/f'shap_global_{model}__{method}.csv',index=False)
            plt.close('all')
            shap.summary_plot(vals,pd.DataFrame(z,columns=names),show=False,max_display=18)
            plt.title(f'{profile}: {model.upper()} / {method} — SHAP ({unit})')
            plt.tight_layout();plt.savefig(out/f'shap_summary_{model}__{method}.png',dpi=140,bbox_inches='tight');plt.close('all')
            case=pd.DataFrame([get_case(local_kind,profile)],columns=features)
            zd=np.asarray(pipe[:-1].transform(case),dtype=float)
            local_vals,local_base=unpack_shap(explainer,zd)
            score=float(pipe.predict_proba(case)[0,1])
            explanation=shap.Explanation(values=local_vals[0],base_values=local_base,
                                         data=zd[0],feature_names=names)
            plt.close('all')
            shap.plots.waterfall(explanation,max_display=min(12,len(names)),show=False)
            plt.title(f'Fictional {local_kind} symptoms | {profile} {model}/{method} | raw score {score:.3f}\nSHAP units: {unit}')
            plt.tight_layout();plt.savefig(out/f'shap_local_{local_kind}_{model}__{method}.png',dpi=140,bbox_inches='tight');plt.close('all')
            payload={'fictional':True,'scenario':local_kind,'model_score_not_calibrated_probability':score,
                     'SHAP_units':unit,'SHAP_expected_value':local_base,
                     'warning':'Not a patient or true diagnosis; NEVER used to train, test or tune models.',
                     'inputs':get_case(local_kind,profile)}
            (out/f'shap_local_{local_kind}_{model}__{method}.json').write_text(json.dumps(payload,indent=2))
            print(f'{profile} {model}/{method}: explained {len(z)} records; saved plots ({unit}); raw fictional score {score:.3f}',flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=list(SCHEMAS),default='basic')
    p.add_argument('--models',nargs='+',choices=['lr','rf','xgb'],default=['lr','rf','xgb'])
    p.add_argument('--methods',nargs='+',choices=['full','mi','pafs','corr'],default=['full','mi','pafs'])
    p.add_argument('--sample-size',type=int,default=100)
    p.add_argument('--local-kind',choices=['lower','higher'],default='higher')
    p.add_argument('--data-path',type=Path)
    p.add_argument('--output-dir',type=Path)
    a=p.parse_args();explain(a.profile,a.models,a.methods,a.sample_size,a.data_path,a.output_dir,a.local_kind)
