"""Fictional interface-only examples. NOT drawn from the real dataset.

These cases have NO diagnoses or verified labels, are NEVER used in train/CV/test,
and cannot estimate real clinical risk.
"""
from .config import SCHEMAS

LOW_SYMPTOMS={
 'age_years':29.,'weight_kg':61.,'height_cm':165.,'waist_in':29.,'hip_in':39.,
 'cycle_irregular':0.,'cycle_length_days':5.,'weight_gain':0.,'hair_growth':0.,
 'skin_darkening':0.,'hair_loss':0.,'pimples':0.,'fast_food':0.,'regular_exercise':1.,
 'pulse_bpm':75.,'respiratory_rate':16.,'hemoglobin':12.9,'pregnant':0.,'abortions':0.,
 'hcg1':1.0,'hcg2':1.0,'fsh':6.4,'lh':5.6,'tsh':2.2,'amh':3.0,
 'prolactin':15.,'vitamin_d3':28.,'progesterone':1.0,'random_blood_sugar':92.,
 'systolic_bp':112.,'diastolic_bp':74.,'follicle_left':6.,'follicle_right':5.,
 'follicle_size_left':5.5,'follicle_size_right':5.7,'endometrium_mm':7.2,
}
HIGH_SYMPTOMS={
 'age_years':27.,'weight_kg':79.,'height_cm':162.,'waist_in':38.,'hip_in':43.,
 'cycle_irregular':1.,'cycle_length_days':7.,'weight_gain':1.,'hair_growth':1.,
 'skin_darkening':1.,'hair_loss':1.,'pimples':1.,'fast_food':1.,'regular_exercise':0.,
 'pulse_bpm':82.,'respiratory_rate':17.,'hemoglobin':12.4,'pregnant':0.,'abortions':0.,
 'hcg1':1.0,'hcg2':1.0,'fsh':7.6,'lh':14.2,'tsh':3.1,'amh':7.2,
 'prolactin':19.,'vitamin_d3':21.,'progesterone':1.0,'random_blood_sugar':116.,
 'systolic_bp':126.,'diastolic_bp':82.,'follicle_left':17.,'follicle_right':16.,
 'follicle_size_left':5.9,'follicle_size_right':6.2,'endometrium_mm':8.5,
}

def get_case(kind='lower',profile='basic'):
    if kind not in {'lower','higher'}:raise ValueError(kind)
    if profile not in SCHEMAS:raise ValueError(profile)
    values=dict(LOW_SYMPTOMS if kind=='lower' else HIGH_SYMPTOMS)
    values['bmi']=values['weight_kg']/(values['height_cm']/100)**2
    values['waist_hip_ratio']=values['waist_in']/values['hip_in']
    values['fsh_lh_ratio']=values['fsh']/values['lh']
    return {col:values[col] for col in SCHEMAS[profile]}
