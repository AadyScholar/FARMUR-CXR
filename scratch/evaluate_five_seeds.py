import os
import json
import time
import numpy as np
import pandas as pd
import h5py
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from scipy import stats

seeds = [42, 43, 44, 45, 46]
classes = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion']

# Load split and metadata
split_df = pd.read_csv('data/splits/b2_train_val_split.csv')
val_mask = (split_df['split'] == 'val').to_numpy()
val_df = split_df[val_mask].reset_index(drop=True)

# Load demographic metadata
train_csv_path = '/Users/aady/Downloads/archive/train.csv'
raw_df = pd.read_csv(train_csv_path, usecols=['Path', 'Sex', 'Age', 'Frontal/Lateral'])
raw_frontal = raw_df[raw_df['Frontal/Lateral'] == 'Frontal'].reset_index(drop=True)
val_frontal = raw_frontal[val_mask].reset_index(drop=True)

sexes = val_frontal['Sex'].fillna('Unknown').to_numpy()
ages = val_frontal['Age'].fillna(-1).to_numpy()
age_bins = []
for a in ages:
    if a < 0:
        age_bins.append('Unknown')
    elif a <= 40:
        age_bins.append('0-40')
    elif a <= 60:
        age_bins.append('41-60')
    elif a <= 75:
        age_bins.append('61-75')
    else:
        age_bins.append('>75')
age_bins = np.array(age_bins)

print(f'Metadata aligned. Val samples: {len(val_df)}')

# Load features and labels
with h5py.File('data/features/b2_densenet121_features.h5', 'r') as h5:
    all_features = h5['features'][:]
    all_labels = h5['labels'][:]
    val_features = all_features[val_mask]
    val_labels = all_labels[val_mask].astype(np.float32)

print(f'Val features shape: {val_features.shape}, dtype: {val_features.dtype}')

eval_records = []

for s in seeds:
    for arm in ['b2_a', 'b2_b']:
        w_path = f'checkpoints/b2/{arm}_seed{s}_step23880.weights.h5'
        with h5py.File(w_path, 'r') as hf:
            w = hf['layers/dense/vars/0'][:]
            b = hf['layers/dense/vars/1'][:]
            
        logits = np.dot(val_features, w) + b
        probs = 1.0 / (1.0 + np.exp(-logits))
        
        per_class = {}
        for i, c in enumerate(classes):
            y_t = val_labels[:, i]
            y_l = logits[:, i]
            y_p = probs[:, i]
            
            roc_l = float(roc_auc_score(y_t, y_l))
            roc_p = float(roc_auc_score(y_t, y_p))
            pr_auc = float(average_precision_score(y_t, y_l))
            
            # Confusion matrix at 0.5
            p_bin = (y_p >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_t, p_bin, labels=[0, 1]).ravel()
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            
            # Saturation tails
            sat_ge_99 = float(np.mean(y_p >= 0.99))
            sat_ge_999 = float(np.mean(y_p >= 0.999))
            sat_le_01 = float(np.mean(y_p <= 0.01))
            sat_le_001 = float(np.mean(y_p <= 0.001))
            exact_1 = int(np.sum(y_p == 1.0))
            exact_0 = int(np.sum(y_p == 0.0))
            
            per_class[c] = {
                'roc_l': roc_l, 'roc_p': roc_p, 'pr_auc': pr_auc,
                'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
                'prec': prec, 'rec': rec, 'spec': spec, 'f1': f1,
                'sat_ge_99': sat_ge_99, 'sat_ge_999': sat_ge_999,
                'sat_le_01': sat_le_01, 'sat_le_001': sat_le_001,
                'exact_1': exact_1, 'exact_0': exact_0,
                'mean_logit': float(np.mean(y_l)),
                'min_logit': float(np.min(y_l)),
                'max_logit': float(np.max(y_l))
            }
            
        macro_roc_l = float(np.mean([per_class[c]['roc_l'] for c in classes]))
        macro_roc_p = float(np.mean([per_class[c]['roc_p'] for c in classes]))
        macro_pr = float(np.mean([per_class[c]['pr_auc'] for c in classes]))
        macro_f1 = float(np.mean([per_class[c]['f1'] for c in classes]))
        
        # Demographic metrics
        # Sex
        sex_metrics = {}
        for sx in ['Male', 'Female']:
            mask = (sexes == sx)
            aucs_l = [float(roc_auc_score(val_labels[mask, i], logits[mask, i])) for i in range(5)]
            aucs_p = [float(roc_auc_score(val_labels[mask, i], probs[mask, i])) for i in range(5)]
            sex_metrics[sx] = {
                'count': int(np.sum(mask)),
                'macro_l': float(np.mean(aucs_l)),
                'macro_p': float(np.mean(aucs_p)),
                'by_class_l': aucs_l,
                'by_class_p': aucs_p
            }
        sex_gap_l = float(abs(sex_metrics['Male']['macro_l'] - sex_metrics['Female']['macro_l']))
        sex_gap_p = float(abs(sex_metrics['Male']['macro_p'] - sex_metrics['Female']['macro_p']))
        
        # Age
        age_metrics = {}
        for ab in ['0-40', '41-60', '61-75', '>75']:
            mask = (age_bins == ab)
            aucs_l = [float(roc_auc_score(val_labels[mask, i], logits[mask, i])) for i in range(5)]
            aucs_p = [float(roc_auc_score(val_labels[mask, i], probs[mask, i])) for i in range(5)]
            age_metrics[ab] = {
                'count': int(np.sum(mask)),
                'macro_l': float(np.mean(aucs_l)),
                'macro_p': float(np.mean(aucs_p)),
                'by_class_l': aucs_l,
                'by_class_p': aucs_p
            }
        age_gap_l = float(max(v['macro_l'] for v in age_metrics.values()) - min(v['macro_l'] for v in age_metrics.values()))
        age_gap_p = float(max(v['macro_p'] for v in age_metrics.values()) - min(v['macro_p'] for v in age_metrics.values()))
        
        # Accumulators
        o_path = f'checkpoints/b2/{arm}_seed{s}_step23880.optimizer.npz'
        with np.load(o_path) as npz:
            vw = npz['kernel_rms']
            vb = npz['bias_rms']
            vw_mean = {classes[i]: float(np.mean(vw[:, i])) for i in range(5)}
            vb_val = {classes[i]: float(vb[i]) for i in range(5)}
            
        rec = {
            'seed': s, 'arm': arm,
            'macro_roc_l': macro_roc_l, 'macro_roc_p': macro_roc_p,
            'macro_pr': macro_pr, 'macro_f1': macro_f1,
            'sex_metrics': sex_metrics, 'sex_gap_l': sex_gap_l, 'sex_gap_p': sex_gap_p,
            'age_metrics': age_metrics, 'age_gap_l': age_gap_l, 'age_gap_p': age_gap_p,
            'vw_mean': vw_mean, 'vb_val': vb_val,
            'per_class': per_class
        }
        eval_records.append(rec)

with open('results/b2/five_seeds_detailed_eval.json', 'w') as f:
    json.dump(eval_records, f, indent=2)

print('Saved results/b2/five_seeds_detailed_eval.json successfully!')
