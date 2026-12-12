"""Leakage-aware column selectors. All fit() calls occur inside CV/training partitions.

PAFS = normalized mutual information - beta * maximum absolute correlation
       with previously selected features + gamma * first-domain reward.

These are statistical heuristic components, not clinician-assigned risk weights.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from ..config import SEED

def _mi_scores(X,y,seed):
    X=np.asarray(X,dtype=float)
    discrete = np.array([np.unique(X[:,i]).size<=2 for i in range(X.shape[1])],dtype=bool)
    values = np.nan_to_num(mutual_info_classif(X,np.asarray(y),discrete_features=discrete,random_state=seed))
    return values/(values.max() if values.max()>0 else 1.)

class MutualInformationSelector(BaseEstimator,TransformerMixin):
    def __init__(self,k=8,random_state=SEED):
        self.k=k; self.random_state=random_state
    def fit(self,X,y):
        arr=np.asarray(X)
        self.importance_=_mi_scores(arr,y,self.random_state)
        self.selection_order_ = np.argsort(-self.importance_,kind='stable')[:min(self.k,arr.shape[1])]
        self.selected_indices_=np.sort(self.selection_order_) # order correction!
        return self
    def transform(self,X): return np.asarray(X)[:,self.selected_indices_]
    def get_support(self): return self.selected_indices_

class PAFSSelector(BaseEstimator,TransformerMixin):
    def __init__(self,k=8,beta=0.30,gamma=0.20,feature_names=None,domains=None,random_state=SEED):
        self.k=k;self.beta=beta;self.gamma=gamma;self.feature_names=feature_names
        self.domains=domains;self.random_state=random_state
    def fit(self,X,y):
        arr=np.asarray(X,dtype=float)
        n=arr.shape[1]
        if not self.feature_names or not self.domains or len(self.feature_names)!=n or len(self.domains)!=n:
            raise ValueError('PAFS needs aligned feature_names and domains for input schema')
        self.importance_=_mi_scores(arr,y,self.random_state)
        corr=np.nan_to_num(np.corrcoef(arr.T),nan=0.,posinf=0.,neginf=0.) if n>1 else np.array([[1.]])
        corr=np.clip(np.abs(corr),0,1)
        chosen=[]; unseen=set(self.domains); history=[]
        for rank in range(min(self.k,n)):
            candidates={}
            for j in range(n):
                if j in chosen: continue
                red=max([float(corr[j,s]) for s in chosen],default=0.)
                bonus=float(self.domains[j] in unseen)
                score=float(self.importance_[j]-self.beta*red+self.gamma*bonus)
                candidates[j]=(score,red,bonus)
            best=max(candidates,key=lambda j:(candidates[j][0],self.importance_[j],-j))
            score,red,bonus=candidates[best]
            chosen.append(best)
            unseen.discard(self.domains[best])
            history.append({'rank':rank+1,'feature':self.feature_names[best],
                            'domain':self.domains[best], 'mi_importance':float(self.importance_[best]),
                            'redundancy':red,'domain_bonus':bonus,'final_score':score})
        self.selection_order_=np.asarray(chosen,dtype=int)
        self.selected_indices_=np.sort(self.selection_order_) # same original order as MI
        self.selection_history_=history
        return self
    def transform(self,X): return np.asarray(X)[:,self.selected_indices_]
    def get_support(self): return self.selected_indices_

class CorrelationOnlySelector(BaseEstimator,TransformerMixin):
    def __init__(self,k=8): self.k=k
    def fit(self,X,y=None):
        arr=np.asarray(X,dtype=float);n=arr.shape[1]
        corr=np.abs(np.nan_to_num(np.corrcoef(arr.T),nan=0.)) if n>1 else np.array([[1.]])
        corr=np.clip(corr,0,1)
        selected=[]
        while len(selected)<min(self.k,n):
            choices=[j for j in range(n) if j not in selected]
            if selected: best=min(choices,key=lambda j:(max(corr[j,s] for s in selected),j))
            else: best=min(choices,key=lambda j:((corr[j].sum()-1)/max(n-1,1),j))
            selected.append(best)
        self.selection_order_=np.array(selected,dtype=int)
        self.selected_indices_=np.sort(self.selection_order_)
        return self
    def transform(self,X):return np.asarray(X)[:,self.selected_indices_]
    def get_support(self):return self.selected_indices_
