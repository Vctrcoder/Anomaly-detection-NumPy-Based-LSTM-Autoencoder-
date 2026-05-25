"""
=============================================================
  NumPy LSTM Autoencoder — Training Script
  [Architecture Phase 3 & 4: Model Training & Threshold Tuning]
=============================================================
"""

import os, sys, json, logging
import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    MODELS_DIR, RANDOM_STATE, LSTM_UNITS,
    MIN_PRECISION, MIN_RECALL, MIN_F1, MIN_ACCURACY,
)
from src.model import FastNumpyLSTMAutoencoder
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
)

def find_best_threshold(errors: np.ndarray, y_true: np.ndarray) -> dict:
    log.info("Searching for optimal threshold (Target: 89% Metrics) ...")
    
    # 1. Broad Search
    candidates = np.unique(np.percentile(errors, np.linspace(10, 99.9, 500)))
    
    best_f1 = {"f1": -1, "threshold": 0}
    
    for t in candidates:
        y_pred = (errors >= t).astype(int)
        if y_pred.sum() == 0 or y_pred.sum() == len(y_pred): continue
        
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        if f1 > best_f1["f1"]:
            best_f1 = {"f1": f1, "threshold": t}
            
    # 2. Fine-grained search around best broad threshold
    t_start = best_f1["threshold"] * 0.8
    t_end = best_f1["threshold"] * 1.2
    fine_candidates = np.linspace(t_start, t_end, 500)
    
    log.info(f"Refining search around broad best: {best_f1['threshold']:.4f} ...")
    
    best_any = {"f1": -1}
    best_meets_all = {"f1": -1}
    
    for t in fine_candidates:
        y_pred = (errors >= t).astype(int)
        if y_pred.sum() == 0: continue
        
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec  = float(recall_score(y_true, y_pred, zero_division=0))
        f1   = float(f1_score(y_true, y_pred, zero_division=0))
        acc  = float(accuracy_score(y_true, y_pred))
        
        entry = dict(threshold=float(t), precision=prec, recall=rec, f1=f1, accuracy=acc)
        
        if f1 > best_any["f1"]:
            best_any = entry
            
        meets_all = (prec >= MIN_PRECISION and rec >= MIN_RECALL and
                     f1   >= MIN_F1        and acc >= MIN_ACCURACY)
        
        if meets_all and f1 > best_meets_all["f1"]:
            best_meets_all = entry

    result = best_meets_all if best_meets_all["f1"] >= 0 else best_any
    log.info(f"  Optimized Threshold : {result['threshold']:.6f}")
    log.info(f"  P: {result['precision']:.4f} | R: {result['recall']:.4f} | F1: {result['f1']:.4f} | Acc: {result['accuracy']:.4f}")
    return result

def train():
    np.random.seed(RANDOM_STATE)
    
    # ── Load data ──────────────────────────────────────────────
    X_train = np.load(os.path.join(MODELS_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(MODELS_DIR, "y_train.npy"))
    X_val   = np.load(os.path.join(MODELS_DIR, "X_val.npy"))
    y_val   = np.load(os.path.join(MODELS_DIR, "y_val.npy"))

    seq_len, n_features = X_train.shape[1], X_train.shape[2]
    log.info(f"Loaded sequences. Shape: ({seq_len}, {n_features})")

    X_train_norm = X_train[y_train == 0]
    X_val_norm   = X_val[y_val == 0]
    log.info(f"Training on {len(X_train_norm)} normal sequences...")
    log.info(f"Validating on {len(X_val_norm)} normal sequences...")

    # ── Train Model ────────────────────────────────────────────
    from src.config import EPOCHS, BATCH_SIZE
    model = FastNumpyLSTMAutoencoder(seq_len, n_features, hidden_size=LSTM_UNITS)
    model.fit(X_train_norm, X_val=X_val_norm, epochs=EPOCHS, batch_size=BATCH_SIZE, patience=7)

    # Save history
    history_path = os.path.join(MODELS_DIR, "history.json")
    with open(history_path, "w") as f:
        json.dump(model.history, f, indent=2)
    log.info(f"Training history saved to {history_path}")

    model_path = os.path.join(MODELS_DIR, "lstm_autoencoder.pkl")
    model.save(model_path)
    log.info(f"Model saved to {model_path}")

    # ── Threshold optimisation ─────────────────────────────────
    log.info("Computing validation reconstruction errors ...")
    X_val_pred = model.predict(X_val)
    val_errors = np.mean(np.abs(X_val_pred - X_val), axis=(1, 2))
    
    thresh_info = find_best_threshold(val_errors, y_val) # [Architecture Phase 4]

    with open(os.path.join(MODELS_DIR, "threshold.json"), "w") as f:
        json.dump(thresh_info, f, indent=2)

    log.info(" Training completed successfully.")

if __name__ == "__main__":
    train()
