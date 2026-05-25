
import numpy as np
import os, json

models_dir = r"c:\Users\User\Desktop\New Anomal detection AG\models"
X_test = np.load(os.path.join(models_dir, "X_test.npy"))
y_test = np.load(os.path.join(models_dir, "y_test.npy"))

import sys
sys.path.insert(0, r"c:\Users\User\Desktop\New Anomal detection AG")
from src.model import FastNumpyLSTMAutoencoder

model = FastNumpyLSTMAutoencoder.load(os.path.join(models_dir, "lstm_autoencoder.pkl"))

# Predict on a small subset
X_sub = X_test[:10000]
y_sub = y_test[:10000]
X_pred = model.predict(X_sub)

# Per-feature error
errors = np.abs(X_pred - X_sub) # (N, 10, F)
mean_errors = np.mean(errors, axis=(0, 1))

# Compare Normal vs Anomaly
idx_0 = np.where(y_sub == 0)[0]
idx_1 = np.where(y_sub == 1)[0]

if len(idx_0) > 0 and len(idx_1) > 0:
    err_0 = np.mean(np.abs(X_pred[idx_0] - X_sub[idx_0]), axis=(0, 1))
    err_1 = np.mean(np.abs(X_pred[idx_1] - X_sub[idx_1]), axis=(0, 1))
    
    with open(os.path.join(models_dir, "feature_list.json")) as f:
        features = json.load(f)
        
    print(f"{'Feature':<20} | {'Normal Err':<10} | {'Anomaly Err':<10} | {'Ratio'}")
    print("-" * 60)
    for i, feat in enumerate(features):
        ratio = err_1[i] / err_0[i] if err_0[i] > 0 else 0
        print(f"{feat[:20]:<20} | {err_0[i]:10.4f} | {err_1[i]:10.4f} | {ratio:.2f}")
else:
    print("Not enough samples of both classes in the subset.")
