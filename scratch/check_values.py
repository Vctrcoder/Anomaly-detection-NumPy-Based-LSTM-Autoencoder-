
import numpy as np
import os

models_dir = r"c:\Users\User\Desktop\New Anomal detection AG\models"
X_test = np.load(os.path.join(models_dir, "X_test.npy"))

import sys
sys.path.insert(0, r"c:\Users\User\Desktop\New Anomal detection AG")
from src.model import FastNumpyLSTMAutoencoder

model = FastNumpyLSTMAutoencoder.load(os.path.join(models_dir, "lstm_autoencoder.pkl"))

X_sub = X_test[:10]
X_pred = model.predict(X_sub)

print(f"X_sub range: {np.min(X_sub):.4f} to {np.max(X_sub):.4f}")
print(f"X_pred range: {np.min(X_pred):.4f} to {np.max(X_pred):.4f}")
print(f"First sample, first step, first 5 features:")
print(f"Actual: {X_sub[0, 0, :5]}")
print(f"Pred  : {X_pred[0, 0, :5]}")
