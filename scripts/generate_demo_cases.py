"""Create explicitly fictional app test inputs. The script cannot load training data."""
import csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.demo_cases import get_case
root=Path(__file__).resolve().parents[1]/'data'/'examples'
root.mkdir(parents=True,exist_ok=True)
for profile in ('basic','clinical'):
    records=[{'fictional_scenario':'lower_symptoms',**get_case('lower',profile)},
             {'fictional_scenario':'higher_symptoms',**get_case('higher',profile)}]
    with (root/f'{profile}_fictional_cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
print('Saved fictional, diagnosis-free case values in data/examples/. NEVER train on these.')
