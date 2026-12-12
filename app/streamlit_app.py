"""PAFS research demonstration: basic vs clinical models with fictional presets.

Run from repository root: streamlit run app/streamlit_app.py
WARNING: not a diagnostic, medical advice, or calibrated risk score.
"""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np,pandas as pd
import streamlit as st
from src.config import MODELS_DIR,REPORTS,SCHEMAS,FEATURE_LABELS,BINARY
from src.demo_cases import get_case
from src.models.pipelines import MODEL_LABELS,METHOD_LABELS

st.set_page_config(page_title='PMOS/PCOS PAFS Lab',page_icon='🧬',layout='wide')
st.title('PAFS · Explainable PCOS Classification Research')
st.warning('Research-only classroom demo. **Not a diagnosis, screening tool, medical probability, or medical advice.** '
           'The original labels describe PCOS, not independently verified PMOS. Avoid entering identifiable health information.')
st.caption('Two experiments: basic self-report inputs and optional extended clinical measurements. '
           'The expanded clinical model may use ultrasound findings involved in the original diagnosis.')

profile=st.radio('Choose model input profile',list(SCHEMAS),horizontal=True,
                 format_func=lambda v:'Basic · self-reported inputs' if v=='basic' else 'Clinical · adds labs, vitals and ultrasound')
meta_file=MODELS_DIR/profile/'metadata.json'
if not meta_file.exists():
    st.error(f'Missing saved {profile} model artifacts. Run: python scripts/train_models.py --profile {profile} --k '+('8' if profile=='basic' else '15'))
    st.stop()
metadata=json.loads(meta_file.read_text())
if 'SYNTHETIC TEST' in metadata.get('dataset_kind',''):
    st.error('Synthetic fixture artifacts were found. Do not use them as real-data model demonstrations.');st.stop()
model_files={}
for file in (MODELS_DIR/profile).glob('*__*.joblib'):
    parts=file.stem.split('__')
    if len(parts)==2 and parts[0] in metadata['classifiers'] and parts[1] in metadata['methods']:
        model_files[(parts[0],parts[1])]=file
if not model_files:
    st.error('No fitted pipelines found.');st.stop()

c1,c2=st.columns(2)
with c1:
    models=sorted({a for a,b in model_files},key=lambda x:['lr','rf','xgb'].index(x))
    classifier=st.selectbox('Classifier',models,format_func=lambda x:MODEL_LABELS[x],
                            index=models.index('rf') if 'rf' in models else 0)
with c2:
    strategies=[b for a,b in model_files if a==classifier]
    strategies=sorted(strategies,key=lambda x:['full','mi','pafs','corr'].index(x))
    method=st.selectbox('Feature-selection method',strategies,format_func=lambda x:METHOD_LABELS[x],
                        index=strategies.index('pafs') if 'pafs' in strategies else 0)

@st.cache_resource(show_spinner="Loading trained model...")
def get_pipe(path):
    return joblib.load(path)

all_features = list(SCHEMAS[profile])

st.subheader('Fictional test scenarios and input fields')
preset=st.selectbox('Choose an illustrative case (never used for training)',
                    ['Lower-symptom fictional case','Higher-symptom fictional case','Blank / manual entry'],index=0)
case_kind='higher' if preset.startswith('Higher') else 'lower'
case=get_case(case_kind,profile) if preset!='Blank / manual entry' else get_case('lower',profile)
if preset=='Blank / manual entry':
    case={f:(np.nan if f in BINARY else case[f]) for f in case}

with st.form('patient_values'):
    st.caption('Numerical clinical fields are optional: leave blank if unavailable. Blank fields are imputed with '
               'training-set medians by the saved pipeline. These are illustrative data and do not carry diagnosis labels.')
    values={}
    for group in dict.fromkeys(SCHEMAS[profile].values()):
        st.markdown('#### '+group)
        fields=[f for f in all_features if SCHEMAS[profile][f]==group]
        cols=st.columns(3)
        for j,f in enumerate(fields):
            with cols[j%3]:
                label=FEATURE_LABELS[f]
                default=case.get(f,np.nan)
                if f in {'bmi','waist_hip_ratio','fsh_lh_ratio'}:
                    st.caption(f'{label}: calculated automatically when components are supplied')
                    continue
                if f in BINARY:
                    options=['Unknown','No','Yes']
                    index=0 if pd.isna(default) else (2 if default==1 else 1)
                    value=st.selectbox(label,options,index=index,key=f'{profile}_{preset}_{f}')
                    values[f]={'Unknown':np.nan,'No':0.,'Yes':1.}[value]
                else:
                    # Text input intentionally permits unknown lab/ultrasound readings.
                    start='' if pd.isna(default) or (preset=='Blank / manual entry' and f not in all_features[:6]) else f'{default:g}'
                    values[f]=st.text_input(label,value=start,key=f'{profile}_{preset}_{f}')
    sent=st.form_submit_button('Run illustrative case',type='primary')

if sent:
    try:
        with st.spinner("Loading selected model..."):
            pipe = get_pipe(str(model_files[(classifier, method)]))

            selected = (
                all_features
                if method == "full"
                else [
                    all_features[i]
                    for i in pipe.named_steps["selector"].get_support()
                ]
            )
        for f in list(values):
            if isinstance(values[f],str):
                values[f]=float(values[f]) if values[f].strip() else np.nan
        for f in ('age_years','height_cm','weight_kg'):
            if f in values and pd.notna(values[f]) and values[f]<=0:
                raise ValueError(f'{FEATURE_LABELS[f]} must be positive')
        if pd.notna(values.get('weight_kg',np.nan)) and pd.notna(values.get('height_cm',np.nan)) and values['height_cm']>0:
            values['bmi']=values['weight_kg']/(values['height_cm']/100)**2
        else:values['bmi']=np.nan
        if profile=='clinical':
            w,h=values.get('waist_in',np.nan),values.get('hip_in',np.nan)
            values['waist_hip_ratio']=w/h if pd.notna(w) and pd.notna(h) and h>0 else np.nan
            fsh,lh=values.get('fsh',np.nan),values.get('lh',np.nan)
            values['fsh_lh_ratio']=fsh/lh if pd.notna(fsh) and pd.notna(lh) and lh>0 else np.nan
        X=pd.DataFrame([values],columns=all_features)
        score=float(pipe.predict_proba(X)[0,1])
        st.subheader('Research model output')
        a,b,c=st.columns(3)
        a.metric('Raw PCOS-label model score',f'{score:.3f}')
        b.metric('Selected predictors',f'{len(selected)} / {len(all_features)}')
        c.metric('Groups retained',f'{len({SCHEMAS[profile][f] for f in selected})} / {len(set(SCHEMAS[profile].values()))}')
        st.info('The displayed value is an uncalibrated model classification output, NOT the chance of having PMOS/PCOS. '
                'The fictional preset has no true diagnosis.')
        st.dataframe(pd.DataFrame({'Retained feature':[FEATURE_LABELS[f] for f in selected],
                                   'Group':[SCHEMAS[profile][f] for f in selected]}),hide_index=True)
    except ValueError as exc:
        st.error('Please enter valid numeric measurements or leave them blank: '+str(exc))
    except Exception as exc:
        st.exception(exc)

st.divider()
st.subheader('Experimental performance (original held-out records)')
results=REPORTS/profile/'model_comparison.csv'
if results.exists():
    df=pd.read_csv(results)
    cols=['model_label','selection_label','cv_f1_mean','cv_f1_std','f1','recall','roc_auc','feature_count','domain_coverage']
    st.dataframe(df[cols],hide_index=True)
else:
    st.info('Train this profile to see measured comparisons here.')
st.caption('Clinical models can appear stronger because ultrasound measurements partially encode the original diagnostic criteria. '
           'These results are neither prospective nor externally validated.')
