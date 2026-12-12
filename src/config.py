"""Explicit input schemas and source-column definitions. Targets and IDs are never predictors.

Clinical mode uses a broad, auditable subset of original columns, not every raw column:
patient identifiers and blood-group encodings/marriage duration are deliberately omitted.
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / 'data' / 'raw'
REPORTS = ROOT / 'reports'
FIGURES = REPORTS / 'figures'
MODELS_DIR = ROOT / 'models'
SEED = 42
TARGET = 'pcos_label'

BASIC_DOMAINS = {
    'age_years': 'Basic measurements', 'weight_kg': 'Basic measurements',
    'height_cm': 'Basic measurements', 'bmi': 'Basic measurements',
    'waist_in': 'Basic measurements', 'hip_in': 'Basic measurements',
    'cycle_irregular': 'Reproductive history', 'cycle_length_days': 'Reproductive history',
    'weight_gain': 'Symptoms', 'hair_growth': 'Symptoms',
    'skin_darkening': 'Symptoms', 'hair_loss': 'Symptoms', 'pimples': 'Symptoms',
    'fast_food': 'Lifestyle', 'regular_exercise': 'Lifestyle',
}
# Extra fields found in original 45-column Kottarathil source.
# Do not interpret model-selected features as medically validated biomarkers.
CLINICAL_EXTRA_DOMAINS = {
    'pulse_bpm': 'Vitals and metabolic', 'respiratory_rate': 'Vitals and metabolic',
    'hemoglobin': 'Hormones and laboratory',
    'pregnant': 'Reproductive and ovarian', 'abortions': 'Reproductive and ovarian',
    'hcg1': 'Hormones and laboratory', 'hcg2': 'Hormones and laboratory',
    'fsh': 'Hormones and laboratory', 'lh': 'Hormones and laboratory',
    'fsh_lh_ratio': 'Hormones and laboratory', 'waist_hip_ratio': 'Vitals and metabolic',
    'tsh': 'Hormones and laboratory', 'amh': 'Hormones and laboratory',
    'prolactin': 'Hormones and laboratory', 'vitamin_d3': 'Hormones and laboratory',
    'progesterone': 'Hormones and laboratory', 'random_blood_sugar': 'Vitals and metabolic',
    'systolic_bp': 'Vitals and metabolic', 'diastolic_bp': 'Vitals and metabolic',
    'follicle_left': 'Reproductive and ovarian', 'follicle_right': 'Reproductive and ovarian',
    'follicle_size_left': 'Reproductive and ovarian', 'follicle_size_right': 'Reproductive and ovarian',
    'endometrium_mm': 'Reproductive and ovarian',
}
# In clinical setting, interpret basic variables using broader biological domains.
CLINICAL_DOMAINS = {
    **{k: ('Vitals and metabolic' if v == 'Basic measurements' else
           'Reproductive and ovarian' if v == 'Reproductive history' else
           'Symptoms and lifestyle') for k,v in BASIC_DOMAINS.items()},
    **CLINICAL_EXTRA_DOMAINS,
}
SCHEMAS = {'basic': BASIC_DOMAINS, 'clinical': CLINICAL_DOMAINS}
FEATURES = list(BASIC_DOMAINS)  # backwards compatibility for EDA/notebooks
FEATURE_DOMAINS = BASIC_DOMAINS
BINARY = {'cycle_irregular', 'weight_gain', 'hair_growth', 'skin_darkening',
          'hair_loss', 'pimples', 'fast_food', 'regular_exercise', 'pregnant'}
FEATURE_LABELS = {
 'age_years':'Age (years)', 'weight_kg':'Weight (kg)', 'height_cm':'Height (cm)',
 'bmi':'BMI (kg/m²)', 'waist_in':'Waist (inches)', 'hip_in':'Hip (inches)',
 'cycle_irregular':'Irregular menstrual cycles', 'cycle_length_days':'Bleeding duration (days)',
 'weight_gain':'Weight gain', 'hair_growth':'Excess body/facial hair',
 'skin_darkening':'Skin darkening', 'hair_loss':'Hair loss', 'pimples':'Acne',
 'fast_food':'Fast-food intake', 'regular_exercise':'Regular exercise',
 'pulse_bpm':'Pulse rate (bpm)', 'respiratory_rate':'Respiratory rate (breaths/min)',
 'hemoglobin':'Hemoglobin (g/dL)', 'pregnant':'Pregnant (at original data collection)',
 'abortions':'Number of abortions (source terminology)', 'hcg1':'I beta-hCG (mIU/mL)',
 'hcg2':'II beta-hCG (mIU/mL)', 'fsh':'FSH (mIU/mL)', 'lh':'LH (mIU/mL)',
 'fsh_lh_ratio':'FSH/LH ratio', 'waist_hip_ratio':'Waist/hip ratio',
 'tsh':'TSH (mIU/L)', 'amh':'AMH (ng/mL)', 'prolactin':'Prolactin (ng/mL)',
 'vitamin_d3':'Vitamin D3 (ng/mL)', 'progesterone':'Progesterone (ng/mL)',
 'random_blood_sugar':'Random blood sugar (mg/dL)',
 'systolic_bp':'Systolic BP (mmHg)', 'diastolic_bp':'Diastolic BP (mmHg)',
 'follicle_left':'Follicle count (left)', 'follicle_right':'Follicle count (right)',
 'follicle_size_left':'Follicle size (left, mm)', 'follicle_size_right':'Follicle size (right, mm)',
 'endometrium_mm':'Endometrium thickness (mm)',
}
SOURCES = {'primary':'https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos',
           'secondary':'https://www.kaggle.com/datasets/sahilkoli04/pcos2023'}
