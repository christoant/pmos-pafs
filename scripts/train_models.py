"""Train 3 classifiers × 3 selectors for one input profile, with leakage-free CV.

Examples:
  python scripts/train_models.py --profile basic --k 8
  python scripts/train_models.py --profile clinical --k 15
  python scripts/train_models.py --profile clinical --k 15 --include-correlation

IMPORTANT: predefine k using training-only CV, not by comparing held-out test F1.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,roc_curve,confusion_matrix
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from src.config import SEED, SCHEMAS, MODELS_DIR, REPORTS,TARGET
from src.data.loader import load_primary
from src.models.pipelines import build_pipeline,CLASSIFIERS,METHODS,MODEL_LABELS,METHOD_LABELS

def evaluate(y_true,pred,p):
    tn,fp,fn,tp=confusion_matrix(y_true,pred,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y_true,pred)),
            'precision':float(precision_score(y_true,pred,zero_division=0)),
            'recall':float(recall_score(y_true,pred,zero_division=0)),
            'f1':float(f1_score(y_true,pred,zero_division=0)),
            'roc_auc':float(roc_auc_score(y_true,p)),
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def draw_figures(df, curves, path):
    path.mkdir(exist_ok=True,parents=True)
    for metric,fn in [('f1','05_f1_by_classifier.png'),('recall','05_recall_by_classifier.png'),('roc_auc','06_roc_auc_by_classifier.png')]:
        pivot=df.pivot(index='classifier',columns='method',values=metric)
        pivot=pivot.reindex(index=[m for m in CLASSIFIERS if m in pivot.index],columns=[m for m in (*METHODS,'corr') if m in pivot.columns])
        ax=pivot.plot.bar(figsize=(8.4,4.3),ylim=(0,1.04),rot=0)
        ax.set(title=f'Held-out {metric.upper()} — {path.parent.name}',xlabel='',ylabel=metric.upper())
        ax.legend(title='Selection',fontsize=8)
        plt.tight_layout();plt.savefig(path/fn,dpi=150);plt.close()
    for classifier in df.classifier.unique():
        fig,ax=plt.subplots(figsize=(7,4.7))
        for (model,method),(y,p) in curves.items():
            if model!=classifier:continue
            fpr,tpr,_=roc_curve(y,p)
            ax.plot(fpr,tpr,label=f'{METHOD_LABELS[method]} (AUC={roc_auc_score(y,p):.3f})')
        ax.plot([0,1],[0,1],'--',color='gray',label='Random')
        ax.set(title=f'{MODEL_LABELS[classifier]} ROC — {path.parent.name}',xlabel='False positive rate',ylabel='True positive rate')
        ax.legend(fontsize=8);fig.tight_layout();fig.savefig(path/f'07_roc_{classifier}.png',dpi=150);plt.close(fig)

def train(profile='basic',k=None,classifiers=None,methods=None,cv_folds=5,data_path=None,
          output_dir=None,seed=SEED,test_only=False,beta=.30,gamma=.20):
    if profile not in SCHEMAS:raise ValueError('Unknown profile')
    fields=list(SCHEMAS[profile]);groups=SCHEMAS[profile]
    if k is None:k=8 if profile=='basic' else 15
    if not (1<=k<len(fields)):raise ValueError(f'k must lie between 1 and {len(fields)-1}')
    classifiers=list(classifiers or CLASSIFIERS);methods=list(methods or METHODS)
    root=Path(output_dir) if output_dir else None
    reports=(root/'reports' if root else REPORTS)/profile
    models=(root/'models' if root else MODELS_DIR)/profile
    figures=reports/'figures'
    for d in (models,figures):d.mkdir(parents=True,exist_ok=True)
    df,prov=load_primary(data_path,profile=profile)
    X=df[fields];y=df[TARGET]
    if len(df)<60 or y.nunique()!=2:raise ValueError('Dataset insufficient or missing binary labels')
    Xtrain,Xtest,ytrain,ytest=train_test_split(X,y,test_size=.20,stratify=y,random_state=seed)
    folds=StratifiedKFold(n_splits=cv_folds,shuffle=True,random_state=seed)
    rows=[];selected_rows=[]; histories=[];curves={}
    for clf in classifiers:
        for method in methods:
            pipe=build_pipeline(clf,method,profile=profile,k=k,beta=beta,gamma=gamma,seed=seed)
            cv=cross_validate(pipe,Xtrain,ytrain,cv=folds,scoring={'f1':'f1','recall':'recall','auc':'roc_auc'},n_jobs=1,error_score='raise')
            pipe.fit(Xtrain,ytrain)
            pred=pipe.predict(Xtest);proba=pipe.predict_proba(Xtest)[:,1]
            selected=fields if method=='full' else [fields[i] for i in pipe.named_steps['selector'].get_support()]
            record={'profile':profile,'classifier':clf,'model_label':MODEL_LABELS[clf],
                    'method':method,'selection_label':METHOD_LABELS[method],
                    'feature_count':len(selected),'domain_coverage':len(set(groups[f] for f in selected)),
                    'domain_coverage_ratio':len(set(groups[f] for f in selected))/len(set(groups.values())),
                    'cv_f1_mean':float(cv['test_f1'].mean()),'cv_f1_std':float(cv['test_f1'].std()),
                    'cv_recall_mean':float(cv['test_recall'].mean()),'cv_auc_mean':float(cv['test_auc'].mean()),
                    **evaluate(ytest,pred,proba)}
            rows.append(record)
            for i,f in enumerate(selected):selected_rows.append({'profile':profile,'classifier':clf,'method':method,
                                                                 'index_original':fields.index(f),'feature':f,'domain':groups[f]})
            if method=='pafs':
                histories.extend([{'profile':profile,'classifier':clf,**x} for x in pipe.named_steps['selector'].selection_history_])
            joblib.dump(pipe,models/f'{clf}__{method}.joblib')
            curves[(clf,method)]=(ytest.to_numpy(),proba)
            print(f'{profile:8} {MODEL_LABELS[clf]:20} {METHOD_LABELS[method]:18} CV F1 {record["cv_f1_mean"]:.3f} | test F1 {record["f1"]:.3f} | recall {record["recall"]:.3f} | AUC {record["roc_auc"]:.3f} | {len(selected)} features, {record["domain_coverage"]} groups',flush=True)
    result=pd.DataFrame(rows)
    result.to_csv(reports/'model_comparison.csv',index=False)
    pd.DataFrame(selected_rows).to_csv(reports/'selected_features.csv',index=False)
    if histories:pd.DataFrame(histories).to_csv(reports/'pafs_selection_history.csv',index=False)
    for clf in classifiers:
        a=set(result[(result.classifier==clf)&(result.method=='mi')].method)
        if a and 'pafs' in methods:
            mi=set(x['feature'] for x in selected_rows if x['classifier']==clf and x['method']=='mi')
            pf=set(x['feature'] for x in selected_rows if x['classifier']==clf and x['method']=='pafs')
            print(f'    {clf}: MI vs PAFS subset identical? {mi==pf}',flush=True)
    meta={'profile':profile,'source_path':prov['source_path'],
          'source_file_sha256':hashlib.sha256(Path(prov['source_path']).read_bytes()).hexdigest(),
          'raw_rows':prov['raw_rows'],'rows':len(df),'train_rows':len(Xtrain),'test_rows':len(Xtest),
          'duplicate_rows_removed':prov['duplicate_rows_removed'], 'unavailable_features':prov['unavailable_features'],
          'excluded_original_columns':prov['excluded_original_columns'],
          'dataset_kind':'SYNTHETIC TEST FIXTURE — DO NOT REPORT' if test_only else 'ORIGINAL KOTTARATHIL (VERIFY SOURCE)',
          'features':fields,'domains':groups,'k':k,'beta':beta,'gamma':gamma,
          'seed':seed,'test_fraction':.20,'cv_folds':cv_folds,'classifiers':classifiers,'methods':methods,
          'class_counts':{str(i):int(v) for i,v in y.value_counts().items()},
          'limitations':'PCOS retrospective labels; not validated PMOS diagnoses. Ultrasound features may overlap diagnostic criteria; internal validation only; synthetic demos never used in training.'}
    (models/'metadata.json').write_text(json.dumps(meta,indent=2))
    draw_figures(result,curves,figures)
    print('Saved:',reports/'model_comparison.csv','and',models)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=list(SCHEMAS),default='basic')
    p.add_argument('--k',type=int,default=None)
    p.add_argument('--models',nargs='+',choices=CLASSIFIERS,default=list(CLASSIFIERS))
    p.add_argument('--methods',nargs='+',choices=(*METHODS,'corr'),default=list(METHODS))
    p.add_argument('--include-correlation',action='store_true')
    p.add_argument('--cv',type=int,default=5)
    p.add_argument('--data-path',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--smoke-test',action='store_true')
    p.add_argument('--beta',type=float,default=.30);p.add_argument('--gamma',type=float,default=.20)
    a=p.parse_args();active=list(a.methods)
    if a.include_correlation and 'corr' not in active:active.append('corr')
    train(profile=a.profile,k=a.k,classifiers=a.models,methods=active,cv_folds=a.cv,
          data_path=a.data_path,output_dir=a.output_dir,test_only=a.smoke_test,beta=a.beta,gamma=a.gamma)
