
import numpy as np
import os

models_dir = r"c:\Users\User\Desktop\New Anomal detection AG\models"
X_test = np.load(os.path.join(models_dir, "X_test.npy"))
y_test = np.load(os.path.join(models_dir, "y_test.npy"))

import sys
sys.path.insert(0, r"c:\Users\User\Desktop\New Anomal detection AG")
from src.model import FastNumpyLSTMAutoencoder

model = FastNumpyLSTMAutoencoder.load(os.path.join(models_dir, "lstm_autoencoder.pkl"))

# Predict on 50k
X_sub = X_test[:50000]
y_sub = y_test[:50000]
X_pred = model.predict(X_sub)
errors = np.mean(np.abs(X_pred - X_sub), axis=(1, 2))

err_0 = errors[y_sub == 0]
err_1 = errors[y_sub == 1]

print(f"Normal  (N={len(err_0)}): min={np.min(err_0):.4f}, mean={np.mean(err_0):.4f}, max={np.max(err_0):.4f}, p95={np.percentile(err_0, 95):.4f}")
print(f"Anomaly (N={len(err_1)}): min={np.min(err_1):.4f}, mean={np.mean(err_1):.4f}, max={np.max(err_1):.4f}, p5={np.percentile(err_1, 5):.4f}")
