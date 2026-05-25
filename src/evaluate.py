"""
=============================================================
  Model Evaluation on Test Set
=============================================================
"""

import os, sys, json, logging
import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import MODELS_DIR
from src.model import FastNumpyLSTMAutoencoder

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report,
)

def evaluate():
    model_path = os.path.join(MODELS_DIR, "lstm_autoencoder.pkl")
    if not os.path.exists(model_path):
        log.error("Model not found. Run  python src/train.py  first.")
        return

    log.info("Loading  LSTM Autoencoder...")
    model = FastNumpyLSTMAutoencoder.load(model_path)

    with open(os.path.join(MODELS_DIR, "threshold.json")) as f:
        thresh_data = json.load(f)
    threshold = thresh_data["threshold"]

    X_test = np.load(os.path.join(MODELS_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(MODELS_DIR, "y_test.npy"))

    log.info("Running inference ...")
    X_pred = model.predict(X_test)
    errors = np.mean(np.abs(X_pred - X_test), axis=(1, 2))
    y_pred = (errors >= threshold).astype(int)

    acc  = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec  = float(recall_score(y_test, y_pred, zero_division=0))
    f1   = float(f1_score(y_test, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_test, errors))
    except Exception:
        auc = 0.0
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    log.info("\n" + "═" * 55)
    log.info(f"  Accuracy  : {acc*100:6.2f}%")
    log.info(f"  Precision : {prec*100:6.2f}%")
    log.info(f"  Recall    : {rec*100:6.2f}%")
    log.info(f"  F1-Score  : {f1*100:6.2f}%")
    log.info("═" * 55)
    log.info("  Confusion Matrix:")
    log.info(f"    [ {tn:7d} | {fp:7d} ] (TN | FP)")
    log.info(f"    [ {fn:7d} | {tp:7d} ] (FN | TP)")
    log.info("═" * 55)

    results = dict(
        accuracy=acc, precision=prec, recall=rec,
        f1=f1, roc_auc=auc, confusion_matrix=cm.tolist(),
        threshold=threshold, n_test=int(len(y_test)),
        n_anomalies=int(y_pred.sum()), n_normal=int((y_pred == 0).sum()),
    )
    with open(os.path.join(MODELS_DIR, "evaluation_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results

if __name__ == "__main__":
    evaluate()
