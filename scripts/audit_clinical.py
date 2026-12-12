"""Inspect full clinical candidate coverage without exporting individual records."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.config import SCHEMAS,REPORTS,TARGET
from src.data.loader import load_primary

def audit(path=None,out=None):
    frame,metadata=load_primary(path,profile='clinical')
    dest=Path(out) if out else REPORTS/'clinical'
    dest.mkdir(parents=True,exist_ok=True)
    rows=[{'feature':f,'group':group,'missing_count':int(frame[f].isna().sum()),
           'missing_pct':round(100*frame[f].isna().mean(),2),
           'unique_values':int(frame[f].nunique(dropna=True)),
           'present_in_raw':f in metadata['available_features']}
          for f,group in SCHEMAS['clinical'].items()]
    feature_audit = pd.DataFrame(rows)
    feature_audit.to_csv(dest/'feature_audit.csv',index=False)
    figures=dest/'figures'
    figures.mkdir(exist_ok=True,parents=True)
    ordered=feature_audit.sort_values('missing_pct',ascending=True)
    fig,ax=plt.subplots(figsize=(9,11))
    ax.barh(ordered.feature,ordered.missing_pct)
    ax.set(xlabel='Missing values (%)', title='Clinical feature missingness')
    fig.tight_layout();fig.savefig(figures/'01_clinical_missingness.png',dpi=150);plt.close(fig)
    available=frame[list(SCHEMAS['clinical'])]
    corr=available.corr(numeric_only=True)
    fig,ax=plt.subplots(figsize=(13,12))
    im=ax.imshow(corr.to_numpy(),vmin=-1,vmax=1,cmap='coolwarm')
    ax.set_xticks(range(len(corr)),labels=corr.columns,rotation=80,ha='right',fontsize=6)
    ax.set_yticks(range(len(corr)),labels=corr.columns,fontsize=6)
    ax.set_title('Clinical features — Pearson correlation (descriptive, not causal)')
    fig.colorbar(im,ax=ax,shrink=.7)
    fig.tight_layout();fig.savefig(figures/'02_clinical_correlations.png',dpi=150);plt.close(fig)
    summary={'rows':len(frame),'source_columns':len(metadata['raw_columns']),
             'eligible_clinical_features':len(SCHEMAS['clinical']),
             'missing_from_source':metadata['unavailable_features'],
             'excluded_raw_columns':metadata['excluded_original_columns'],
             'target_distribution':{str(i):int(v) for i,v in frame[TARGET].value_counts().items()},
             'caveat':'Some ultrasound fields overlap diagnostic criteria; NOT an early-screening result.'}
    (dest/'clinical_schema_audit.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-path',type=Path);p.add_argument('--report-dir',type=Path)
    a=p.parse_args();audit(a.data_path,a.report_dir)
