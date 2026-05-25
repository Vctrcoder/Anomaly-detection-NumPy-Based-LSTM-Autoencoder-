"""
=============================================================
  Inference Helper (Pure-NumPy LSTM)
=============================================================
"""

import os, sys, json, pickle, logging
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from config import MODELS_DIR, SEQ_LEN

log = logging.getLogger(__name__)

_model     = None
_scaler    = None
_threshold = None
_features  = None

def load_assets():
    global _model, _scaler, _threshold, _features
    from src.model import FastNumpyLSTMAutoencoder

    model_path = os.path.join(MODELS_DIR, "lstm_autoencoder.pkl")
    _model = FastNumpyLSTMAutoencoder.load(model_path)

    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb") as f:
        _scaler = pickle.load(f)

    with open(os.path.join(MODELS_DIR, "threshold.json")) as f:
        d = json.load(f)
        _threshold = d["threshold"]

    with open(os.path.join(MODELS_DIR, "feature_list.json")) as f:
        _features = json.load(f)

    log.info(f"Assets loaded — threshold={_threshold:.6f} features={len(_features)}")
    return _model, _scaler, _threshold, _features

def get_assets():
    global _model, _scaler, _threshold, _features
    if _model is None:
        load_assets()
    return _model, _scaler, _threshold, _features

def predict_window(window: np.ndarray) -> dict:
    model, _, threshold, _ = get_assets()
    x = window[np.newaxis, ...]
    x_pred = model.predict(x)
    error  = float(np.mean(np.abs(x_pred - x)))
    return dict(
        reconstruction_error=round(error, 8),
        threshold=round(threshold, 8),
        is_anomaly=bool(error >= threshold),
    )
