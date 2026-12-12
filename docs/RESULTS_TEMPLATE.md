# Fill using measured runs on the REAL original dataset

| Profile | Classifier | Selection | k | CV F1 | Test F1 | Recall | ROC-AUC | Feature groups |
|---|---|---|---:|---:|---:|---:|---:|---:|
| basic | LR/RF/XGB | full/MI/PAFS | .. | .. | .. | .. | .. | .. |
| clinical | LR/RF/XGB | full/MI/PAFS | .. | .. | .. | .. | .. | .. |

Use CSVs under `reports/<profile>/`. If MI and PAFS select identical feature subsets and the pipeline is correctly order-aligned, the fitted model results should agree. Report failures or no-change findings openly.

**Ablation:** copy cross-validation values from `k_sweep_training_only.csv` and discuss both performance and feature-group coverage / stability. Do not choose k based on repeatedly inspecting held-out F1.
