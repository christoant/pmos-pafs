"""Leakage-aware imputation, selection, scaling and classification pipelines."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ..config import SEED, SCHEMAS
from .selectors import PAFSSelector, MutualInformationSelector, CorrelationOnlySelector
METHODS=('full','mi','pafs')
CLASSIFIERS=('lr','rf','xgb')
METHOD_LABELS={'full':'All features','mi':'Standard MI','pafs':'Proposed PAFS','corr':'Correlation-only'}
MODEL_LABELS={'lr':'Logistic Regression','rf':'Random Forest','xgb':'XGBoost'}

def build_pipeline(model='rf',method='pafs',profile='basic',k=8,beta=.30,gamma=.20,seed=SEED):
    if profile not in SCHEMAS: raise ValueError('Unknown profile '+str(profile))
    if method not in (*METHODS,'corr'): raise ValueError('Unknown method '+str(method))
    if model not in CLASSIFIERS: raise ValueError('Unknown model '+str(model))
    fields=tuple(SCHEMAS[profile].keys())
    domains=tuple(SCHEMAS[profile].values())
    selector={
      'full':'passthrough',
      'mi':MutualInformationSelector(k=k,random_state=seed),
      'pafs':PAFSSelector(k=k,beta=beta,gamma=gamma,feature_names=fields,domains=domains,random_state=seed),
      'corr':CorrelationOnlySelector(k=k)
    }[method]
    if model=='lr':
        clf=LogisticRegression(max_iter=2500,class_weight='balanced',random_state=seed)
        scaler=StandardScaler()
    elif model=='rf':
        clf=RandomForestClassifier(n_estimators=140,min_samples_leaf=2,class_weight='balanced',n_jobs=1,random_state=seed)
        scaler='passthrough'
    else:
        from xgboost import XGBClassifier
        clf=XGBClassifier(n_estimators=110,max_depth=3,learning_rate=.07,subsample=.9,
                          colsample_bytree=.9,n_jobs=1,tree_method='hist',objective='binary:logistic',
                          eval_metric='logloss',random_state=seed,verbosity=0)
        scaler='passthrough'
    return Pipeline([('imputer',SimpleImputer(strategy='median',keep_empty_features=True)),
                     ('selector',selector),('scaler',scaler),('classifier',clf)])
