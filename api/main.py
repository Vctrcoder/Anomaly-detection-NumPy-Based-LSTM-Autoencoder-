"""
=============================================================
  FastAPI Backend — LSTM Anomaly Detection API
  [Architecture Phase 5: Deployment & Real-time Monitoring]
=============================================================
  Endpoints:
    GET  /                   → serve dashboard (index.html)
    GET  /api/metrics        → evaluation results JSON
    GET  /api/simulate       → SSE stream of live predictions
    POST /api/predict        → single-row prediction
    GET  /api/stats          → running session statistics
    POST /api/inject_anomaly → force next N events to be anomaly
"""

import os, sys, json, asyncio, random, logging, time
from pathlib import Path
from typing import AsyncGenerator

import numpy as np
import pandas as pd
import io
from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from sse_starlette.sse import EventSourceResponse

log = logging.getLogger("uvicorn.error")

# ── Project paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR / "src"))
MODELS_DIR   = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="LSTM Anomaly Detection API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=True,
)

# Serve static frontend files
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ── Global state ───────────────────────────────────────────────────────────────
_model     = None
_scaler    = None
_threshold = 0.0
_features  = []
_meta_clipping = {} # Lower and upper bounds for IQR clipping
_X_test    = None          # test sequences for simulation
_y_test    = None
_sim_idx   = 0
_inject_q  = 0             # inject N anomalous events

_stats = dict(total=0, normal=0, anomaly=0, session_start=time.time())
_model_ready = False

PROTO_MAP  = {0: "TCP", 1: "UDP", 2: "ICMP", 3: "HTTP", 4: "DNS"}
STATUS_MAP = {True: "ANOMALY", False: "NORMAL"}

# ── Startup: load all assets ───────────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    global _model, _scaler, _threshold, _features
    global _X_test, _y_test, _model_ready

    # Check that the model exists before trying to load
    model_path = MODELS_DIR / "lstm_autoencoder.pkl"
    if not model_path.exists():
        log.warning(
            "⚠️  Model not found. Run the training pipeline first:\n"
            "    python src/preprocess.py\n"
            "    python src/train.py\n"
            "    python src/evaluate.py"
        )
        return

    try:
        from src.model import FastNumpyLSTMAutoencoder
        import pickle

        log.info("Loading NumPy LSTM Autoencoder ...")
        _model = FastNumpyLSTMAutoencoder.load(str(model_path))

        with open(str(MODELS_DIR / "scaler.pkl"), "rb") as f:
            _scaler = pickle.load(f)

        with open(str(MODELS_DIR / "threshold.json")) as f:
            d = json.load(f)
            _threshold = d["threshold"]

        with open(str(MODELS_DIR / "feature_list.json")) as f:
            _features = json.load(f)

        # Load preprocessing metadata (clipping bounds)
        meta_path = MODELS_DIR / "preprocess_metadata.json"
        if meta_path.exists():
            with open(str(meta_path)) as f:
                _meta_clipping = json.load(f)
            log.info("Loaded preprocessing metadata (clipping bounds)")

        # Load a slice of test sequences for simulation
        x_path = MODELS_DIR / "X_test.npy"
        y_path = MODELS_DIR / "y_test.npy"
        if x_path.exists():
            _X_test = np.load(str(x_path))
            _y_test = np.load(str(y_path))
            log.info(f"Loaded {len(_X_test):,} test sequences for simulation")

        _model_ready = True
        log.info(f"✅ Model ready — threshold={_threshold:.6f}  features={len(_features)}")

    except Exception as e:
        log.error(f"Failed to load model assets: {e}")


# ── Helper: single sequence prediction ────────────────────────────────────────
def _predict_seq(seq: np.ndarray) -> dict:
    """seq shape: (seq_len, n_features), already scaled."""
    x = seq[np.newaxis, ...]
    x_pred = _model.predict(x)
    error  = float(np.mean(np.abs(x_pred - x)))
    return dict(error=error, is_anomaly=bool(error >= _threshold))


# ── Simulate random traffic metadata ─────────────────────────────────────────
def _fake_meta(is_anomaly: bool) -> dict:
    rng = random.SystemRandom()
    src = f"192.168.{rng.randint(1,10)}.{rng.randint(1,254)}"
    dst = f"10.0.{rng.randint(0,5)}.{rng.randint(1,50)}"
    proto = rng.choice(list(PROTO_MAP.values()))
    attack_types = ["DDoS-UDP_Flood", "Mirai-greeth_flood",
                    "Recon-PortScan", "BruteForce-SSH",
                    "Spoofing-DNS", "DoS-SlowHTTPTest",
                    "Web-XSS", "MITM-ArpSpoofing"]
    traffic_type = rng.choice(attack_types) if is_anomaly else "BenignTraffic"
    severity     = rng.choice(["HIGH", "CRITICAL"]) if is_anomaly else None
    return dict(src_ip=src, dst_ip=dst, protocol=proto,
                traffic_type=traffic_type, severity=severity)


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    """Serve the main dashboard HTML."""
    index = FRONTEND_DIR / "index.html"
    if not index.exists():
        return HTMLResponse("<h1>Frontend not found.</h1>", status_code=404)
    return HTMLResponse(index.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    return dict(
        status="ready" if _model_ready else "no_model",
        model_loaded=_model_ready,
        threshold=round(_threshold, 8),
        n_features=len(_features),
    )


@app.get("/api/metrics")
def get_metrics():
    """Return saved test-set evaluation results."""
    path = MODELS_DIR / "evaluation_results.json"
    if not path.exists():
        # Return dummy metrics so the dashboard shows something before training
        return dict(
            accuracy=0.0, precision=0.0,
            recall=0.0, f1=0.0, roc_auc=0.0,
            confusion_matrix=[[0,0],[0,0]],
            threshold=_threshold,
            n_test=0, status="not_evaluated",
        )
    with open(str(path)) as f:
        return json.load(f)


@app.get("/api/stats")
def get_stats():
    elapsed = time.time() - _stats["session_start"]
    rate    = _stats["total"] / max(elapsed, 1)
    return dict(**_stats, uptime_seconds=round(elapsed), rate_per_sec=round(rate, 2))


@app.post("/api/inject_anomaly")
def inject_anomaly(n: int = 5):
    global _inject_q
    _inject_q = max(0, n)
    return dict(status="ok", injected=n)


@app.get("/api/simulate")
async def simulate(speed: float = 1.0):
    """
    Server-Sent Events stream of live traffic predictions.
    speed: events per second (0.5 – 10).
    """
    if not _model_ready:
        raise HTTPException(503, "Model not loaded. Train the model first.")

    speed = max(0.5, min(speed, 10.0))
    delay = 1.0 / speed

    async def event_stream() -> AsyncGenerator:
        global _sim_idx, _inject_q, _stats

        while True:
            try:
                # Decide whether to use a real test sequence or random noise
                if _X_test is not None and len(_X_test) > 0:
                    # Cycle through test sequences
                    idx = _sim_idx % len(_X_test)
                    seq = _X_test[idx].copy()
                    true_label = int(_y_test[idx])
                    _sim_idx += 1

                    # Optionally override with injected anomaly
                    if _inject_q > 0:
                        # pick a known anomaly sequence
                        anom_idx = np.where(_y_test == 1)[0]
                        if len(anom_idx):
                            seq = _X_test[random.choice(anom_idx.tolist())]
                        _inject_q -= 1

                    result = _predict_seq(seq)
                else:
                    # No test data: generate synthetic noise
                    seq   = np.random.randn(10, max(len(_features), 1)).astype(np.float32)
                    result = _predict_seq(seq)
                    true_label = 0

                is_anomaly = result["is_anomaly"]
                meta       = _fake_meta(is_anomaly)

                # Update stats
                _stats["total"]  += 1
                if is_anomaly:
                    _stats["anomaly"] += 1
                else:
                    _stats["normal"]  += 1

                payload = dict(
                    timestamp         = time.strftime("%Y-%m-%dT%H:%M:%S"),
                    reconstruction_error = round(result["error"], 8),
                    threshold            = round(_threshold, 8),
                    is_anomaly           = is_anomaly,
                    true_label           = true_label,
                    **meta,
                    stats = dict(
                        total   = _stats["total"],
                        normal  = _stats["normal"],
                        anomaly = _stats["anomaly"],
                    ),
                )

                yield dict(data=json.dumps(payload))
                await asyncio.sleep(delay)

            except asyncio.CancelledError:
                break

    return EventSourceResponse(event_stream())


@app.post("/api/predict")
async def predict(payload: dict):
    """
    Single-row prediction endpoint.
    Body: { "features": { "feature_name": value, ... } }
    """
    if not _model_ready:
        raise HTTPException(503, "Model not loaded.")

    raw = payload.get("features", {})
    vec = np.array([float(raw.get(f, 0.0)) for f in _features],
                   dtype=np.float32).reshape(1, -1)
    scaled = _scaler.transform(vec)[0]
    seq    = np.tile(scaled, (10, 1))   # repeat to form a window
    result = _predict_seq(seq)
    return dict(
        reconstruction_error = round(result["error"], 8),
        threshold            = round(_threshold, 8),
        is_anomaly           = result["is_anomaly"],
        status               = STATUS_MAP[result["is_anomaly"]],
    )


@app.post("/api/scan_dataset")
async def scan_dataset(file: UploadFile = File(...)):
    """
    Accepts a raw CSV dataset, pre-processes it, generates sequences, 
    and predicts anomalies using the LSTM model in bulk.
    """
    if not _model_ready:
        return dict(error="Model not loaded. Please train first.")
    
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        
        # Ensure selected features are present
        missing = [f for f in _features if f not in df.columns]
        if missing:
            return dict(error=f"Missing {len(missing)} required features from model training (e.g., {missing[0]}).")
            
        X = df[_features].fillna(0).values.astype(np.float32)
        
        # Apply Log Transformation (consistency with training)
        log.info("Applying log1p transformation to uploaded dataset...")
        X = np.log1p(np.abs(X)) * np.sign(X)

        # Apply IQR Clipping using saved training bounds
        if _meta_clipping:
            log.info("Applying IQR clipping to uploaded dataset...")
            low = np.array([_meta_clipping["lower_bounds"].get(f, -np.inf) for f in _features])
            high = np.array([_meta_clipping["upper_bounds"].get(f, np.inf) for f in _features])
            X = np.clip(X, low, high)
            
        X_scaled = _scaler.transform(X)
        
        if len(X_scaled) < 10:
            return dict(error="Dataset is too small to form LSTM sliding windows (minimum 10 rows required).")
            
        # Fast sliding window construction
        shape = (X_scaled.shape[0] - 10 + 1, 10, X_scaled.shape[1])
        strides = (X_scaled.strides[0], X_scaled.strides[0], X_scaled.strides[1])
        seqs = np.lib.stride_tricks.as_strided(X_scaled, shape=shape, strides=strides)
        
        # Batch Predict in chunks to prevent memory errors on massive datasets
        log.info(f"Scanning uploaded dataset ({len(seqs)} sequences)...")
        errors = np.zeros(len(seqs), dtype=np.float32)
        batch_size = 50000 
        
        for i in range(0, len(seqs), batch_size):
            seq_batch = seqs[i:i+batch_size]
            pred_batch = _model.predict(seq_batch)
            errors[i:i+batch_size] = np.mean(np.abs(pred_batch - seq_batch), axis=(1, 2))
        
        anomalies = int(np.sum(errors >= _threshold))
        total = len(errors)
        
        return dict(
            status="success",
            total_sequences=total,
            anomalies=anomalies,
            normal=total - anomalies,
            anomaly_percentage=round(anomalies / total * 100, 2),
            threshold=round(_threshold, 6)
        )
        
    except Exception as e:
        log.error(f"Error scanning dataset: {e}")
        return dict(error=str(e))

