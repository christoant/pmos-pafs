"""Run both clinical and basic experiments, JobAI-style. Use --quick for demonstration."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def call(*args):
    print('> ',sys.executable,*args,flush=True)
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick',action='store_true')
    a=p.parse_args()
    call('scripts/eda.py')
    call('scripts/audit_clinical.py')
    call('scripts/audit_secondary.py')
    for prof,k in [('basic',8),('clinical',15)]:
        extra=['--cv','3','--models','lr','rf'] if a.quick else []
        call('scripts/train_models.py','--profile',prof,'--k',str(k),*extra)
    call('scripts/generate_demo_cases.py')
    print('Finished. Launch app with: streamlit run app/streamlit_app.py')
