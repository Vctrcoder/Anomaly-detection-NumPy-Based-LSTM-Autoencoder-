
import numpy as np
import os

models_dir = r"c:\Users\User\Desktop\New Anomal detection AG\models"

for split in ["train", "val", "test"]:
    y_path = os.path.join(models_dir, f"y_{split}.npy")
    if os.path.exists(y_path):
        y = np.load(y_path)
        total = len(y)
        anomalies = np.sum(y)
        normal = total - anomalies
        print(f"{split.upper()}: Total={total:,}, Normal={normal:,}, Anomalies={anomalies:,} ({anomalies/total:.1%})")
    else:
        print(f"{split.upper()}: Not found")
