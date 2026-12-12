"""TRAIN-ONLY evaluation of feature budgets and PAFS ablations.

NEVER uses held-out test data to choose k/beta/gamma. Choose configuration based
on this CV table, then run scripts/train_models.py ONCE with selected settings.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from src.config import SCHEMAS,REPORTS,SEED,TARGET
from src.data.loader import load_primary
from src.models.pipelines import build_pipeline

def main(profile='basic',budgets=None,models=('rf',),cv=5,data_path=None,output_dir=None,smoke_test=False):
    df,_=load_primary(data_path,profile=profile)
    X=df[list(SCHEMAS[profile])];y=df[TARGET]
    Xtrain,_,ytrain,_=train_test_split(X,y,stratify=y,test_size=.20,random_state=SEED)
    folds=StratifiedKFold(n_splits=cv,shuffle=True,random_state=SEED)
    ks=budgets or ([3,4,6,8,10] if profile=='basic' else [4,8,12,15,20])
    rows=[]
    for model in models:
        for k in ks:
            for name,method,beta,gamma in (
                ('MI only','mi',0.,0.),
                ('MI + redundancy','pafs',.30,0.),
                ('MI + domain coverage','pafs',0.,.20),
                ('PAFS (both)','pafs',.30,.20),
            ):
                pipe=build_pipeline(model=model,method=method,profile=profile,k=k,beta=beta,gamma=gamma)
                cv_data=cross_validate(pipe,Xtrain,ytrain,cv=folds,
                      scoring={'f1':'f1','recall':'recall','roc_auc':'roc_auc'},
                      return_estimator=True,error_score='raise',n_jobs=1)
                groups=[];supports=[]
                fields=list(SCHEMAS[profile]);domain=SCHEMAS[profile]
                for est in cv_data['estimator']:
                    indices=est.named_steps['selector'].get_support()
                    names=[fields[i] for i in indices]
                    groups.append(len(set(domain[f] for f in names)))
                    supports.append(set(indices.tolist()))
                stability=[]
                for i in range(len(supports)):
                    for j in range(i+1,len(supports)):
                        a,b=supports[i],supports[j]
                        stability.append(len(a&b)/len(a|b))
                row={'profile':profile,'classifier':model,'k':k,'ablation':name,
                     'beta':beta,'gamma':gamma,
                     'cv_f1_mean':float(cv_data['test_f1'].mean()),
                     'cv_f1_std':float(cv_data['test_f1'].std()),
                     'cv_recall_mean':float(cv_data['test_recall'].mean()),
                     'cv_auc_mean':float(cv_data['test_roc_auc'].mean()),
                     'cv_domain_coverage_mean':float(np.mean(groups)),
                     'cv_feature_jaccard_mean':float(np.mean(stability))}
                rows.append(row)
                print(f'{profile:8} {model:3} k={k:2} {name:23} CV F1={row["cv_f1_mean"]:.3f}±{row["cv_f1_std"]:.3f} groups={row["cv_domain_coverage_mean"]:.1f} stability={row["cv_feature_jaccard_mean"]:.2f}',flush=True)
    report=((Path(output_dir)/'reports') if output_dir else REPORTS)/profile
    report.mkdir(parents=True,exist_ok=True)
    out=report/'k_sweep_training_only.csv'
    pd.DataFrame(rows).to_csv(out,index=False)
    (report/'k_sweep_readme.txt').write_text('Training-only CV: no held-out rows used to choose k/beta/gamma. Synthetic fixture? '+str(smoke_test)+'\nDo NOT pick the best k from previously inspected held-out test metrics.\n')
    print('Saved',out)
    return pd.DataFrame(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=list(SCHEMAS),default='basic')
    p.add_argument('--k',type=int,nargs='+',default=None)
    p.add_argument('--models',nargs='+',default=['rf'],choices=['rf','lr','xgb'])
    p.add_argument('--cv',type=int,default=5)
    p.add_argument('--data-path',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--smoke-test',action='store_true')
    a=p.parse_args()
    main(a.profile,a.k,a.models,a.cv,a.data_path,a.output_dir,a.smoke_test)
