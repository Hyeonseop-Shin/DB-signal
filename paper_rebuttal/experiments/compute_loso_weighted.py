import json
import numpy as np

loso = json.load(open('/workspace/dbsignal/results/validation/loso_results.json'))

# Extract per-fold data
folds = []
for fold in loso.get('folds', loso.get('results', [])):
    n_test = fold.get('n_test', fold.get('test_size', 0))
    auc_spe = fold.get('auc_spe', fold.get('auc', 0))
    folds.append({'n_test': n_test, 'auc_spe': auc_spe})

# Compute weighted mean
total_n = sum(f['n_test'] for f in folds)
weighted_mean = sum(f['auc_spe'] * f['n_test'] / total_n for f in folds)
unweighted_mean = np.mean([f['auc_spe'] for f in folds])
std = np.std([f['auc_spe'] for f in folds])

print(f'Unweighted mean AUC: {unweighted_mean:.4f} ± {std:.4f}')
print(f'Weighted mean AUC: {weighted_mean:.4f}')
print(f'Fold sizes: {[f["n_test"] for f in folds]}')
