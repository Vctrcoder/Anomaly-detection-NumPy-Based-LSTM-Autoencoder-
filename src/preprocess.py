"""
=============================================================
  CIC-IoT 2023 — Comprehensive Data Preprocessing Pipeline
=============================================================
  Steps:
    1.  Load CSV(s) from the pre-split dataset files
    2.  Strip column-name whitespace
    3.  Drop non-numeric columns (IPs, MACs, strings)
    4.  Replace ±Inf with NaN
    5.  Drop columns with >50% missing values
    6.  Median-impute remaining NaN values
    7.  Drop exact duplicate rows
    8.  Drop zero-variance (constant) columns
    9.  IQR-based outlier clipping  (±3 × IQR)
    10. Binary label encoding  (0 = Normal, 1 = Anomaly)
    11. Mutual-Information feature selection  (top N)
    12. RobustScaler normalisation  (fit on NORMAL train data only)
    13. Sliding-window sequence creation  (shape: N × SEQ_LEN × n_feat)
    14. Persist all artefacts to models/
"""

import os, sys, json, pickle, logging, warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from config import (
    TRAIN_CSV, VALIDATION_CSV, TEST_CSV,
    TRAIN_NROWS, VALIDATION_NROWS, TEST_NROWS,
    LABEL_COLUMN, BENIGN_LABEL,
    N_FEATURES, SEQ_LEN, MODELS_DIR, RANDOM_STATE,
)

from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _load_csv(path: str, nrows=None, label: str = "") -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"\n❌  File not found: {path}\n"
            f"    Please check the paths in src/config.py"
        )
    log.info(f"Loading {label} \u2192 {path.name}  (rows cap: {nrows or 'ALL'})")
    df = pd.read_csv(path, nrows=nrows, low_memory=False)
    # Shuffle after loading to ensure distribution is mixed
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    log.info(f"  Loaded {len(df):,} rows \u00d7 {len(df.columns)} columns (shuffled)")
    return df


def _clean(df: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, pd.Series]:
    """Steps 2-10: clean one dataframe, return (X, y_binary)."""
    # 2. strip column whitespace
    df.columns = df.columns.str.strip()
    log.info(f"  [1] shape after strip      : {df.shape}")
    # separate
    y_raw = df[label_col].astype(str).str.strip()
    X = df.drop(columns=[label_col], errors="ignore").copy()
    # 3. drop non-numeric
    non_num = X.select_dtypes(exclude=[np.number]).columns.tolist()
    X = X.drop(columns=non_num)
    log.info(f"  [2] after drop non-numeric : {X.shape}  (removed {len(non_num)} cols)")
    # 4. replace infinities
    inf_n = np.isinf(X.values).sum()
    X = X.replace([np.inf, -np.inf], np.nan)
    if inf_n:
        log.info(f"  [3] replaced {inf_n:,} ±Inf values with NaN")
    # 5. drop high-missing columns
    miss_ratio = X.isnull().mean()
    hi_miss = miss_ratio[miss_ratio > 0.5].index.tolist()
    X = X.drop(columns=hi_miss)
    log.info(f"  [4] after drop >50% miss   : {X.shape}  (removed {len(hi_miss)} cols)")
    # 6. median impute
    nan_n = X.isnull().sum().sum()
    if nan_n:
        X = X.fillna(X.median(numeric_only=True))
    log.info(f"  [5] imputed {nan_n:,} NaN cells with column median")
    # 7. drop duplicates
    before = len(X) 
    tmp = pd.concat([X, y_raw.rename("__lbl")], axis=1).drop_duplicates()
    X = tmp.drop(columns=["__lbl"]).reset_index(drop=True)
    y_raw = tmp["__lbl"].reset_index(drop=True)
    log.info(f"  [6] removed {before - len(X):,} duplicate rows → {len(X):,} remain")

    # 8. drop constant columns
    sel = VarianceThreshold(threshold=0)
    sel.fit(X)
    const_cols = X.columns[~sel.get_support()].tolist()
    X = X[X.columns[sel.get_support()]]
    log.info(f"  [7] removed {len(const_cols)} zero-variance columns → {X.shape}")

    # 8.5 Log Transformation (Critical for network traffic)
    log.info("  [7.5] applying log1p transformation to squash extreme variance")
    X = np.log1p(np.abs(X)) * np.sign(X)

    # 9. IQR clipping  (3  IQR)
    Q1 = X.quantile(0.25)
    Q3 = X.quantile(0.75)
    IQR = Q3 - Q1
    X = X.clip(lower=Q1 - 3 * IQR, upper=Q3 + 3 * IQR, axis=1)
    log.info(f"  [8] IQR clipping applied (±3×IQR)")

    # 10. binary label
    y_bin = (y_raw != BENIGN_LABEL).astype(int)
    n0, n1 = (y_bin == 0).sum(), (y_bin == 1).sum()
    log.info(f"  [9] labels → Normal: {n0:,}  Anomaly: {n1:,}")

    return X, y_bin

# Mutual Selection

def _select_features(X: pd.DataFrame, y: pd.Series, n: int) -> list[str]:
    """Mutual-Information feature selection on a stratified subsample."""
    log.info(f"  [MI] Selecting top {n} features via Mutual Information ...")
    cap = 80_000
    idx0 = y[y == 0].index
    idx1 = y[y == 1].index
    n0 = min(cap // 2, len(idx0))
    n1 = min(cap // 2, len(idx1))
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = np.concatenate([
        rng.choice(idx0, n0, replace=False),
        rng.choice(idx1, n1, replace=False),
    ])
    Xs = X.loc[sample_idx]
    ys = y.loc[sample_idx]
    scores = mutual_info_classif(Xs, ys, random_state=RANDOM_STATE)
    ranked = pd.Series(scores, index=X.columns).sort_values(ascending=False)
    selected = ranked.head(n).index.tolist()
    log.info(f"       Top 5: {selected[:5]}")
    return selected


def _make_sequences(X: np.ndarray, seq_len: int) -> np.ndarray:
    """Sliding-window: (N, F) → (N-seq_len+1, seq_len, F)."""
    N, F = X.shape
    out = np.lib.stride_tricks.sliding_window_view(X, (seq_len, F))
    return out.reshape(-1, seq_len, F).astype(np.float32)


def _seq_labels(y: np.ndarray, seq_len: int) -> np.ndarray:
    """Label of each window = label of its LAST sample."""
    return y[seq_len - 1:].astype(np.int32)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_preprocessing():
    os.makedirs(MODELS_DIR, exist_ok=True)
    np.random.seed(RANDOM_STATE)

    # ── Load ──────────────────────────────────────────────────────────────────
    df_train = _load_csv(TRAIN_CSV,      TRAIN_NROWS,      "TRAIN")
    df_val   = _load_csv(VALIDATION_CSV, VALIDATION_NROWS, "VAL")
    df_test  = _load_csv(TEST_CSV,       TEST_NROWS,       "TEST")

    # ── Auto-detect label column ───────────────────────────────────────────────
    lbl_col = LABEL_COLUMN
    for df_ in [df_train, df_val, df_test]:
        df_.columns = df_.columns.str.strip()
    if lbl_col not in df_train.columns:
        candidates = [c for c in df_train.columns
                      if c.lower() in ("label", "class", "target", "attack_type")]
        lbl_col = candidates[0] if candidates else df_train.columns[-1]
    log.info(f"Label column detected: '{lbl_col}'")

    # ── Clean ─────────────────────────────────────────────────────────────────
    log.info("\n═══ Cleaning TRAIN ═══")
    X_train, y_train = _clean(df_train, lbl_col)

    log.info("\n═══ Cleaning VALIDATION ═══")
    X_val, y_val = _clean(df_val, lbl_col)

    log.info("\n═══ Cleaning TEST ═══")
    X_test, y_test = _clean(df_test, lbl_col)

    # ── Align columns across splits ───────────────────────────────────────────
    common_cols = list(set(X_train.columns) & set(X_val.columns) & set(X_test.columns))
    X_train = X_train[common_cols]
    X_val   = X_val[common_cols]
    X_test  = X_test[common_cols]
    log.info(f"\nCommon columns after alignment: {len(common_cols)}")

    # ── Feature selection (on train only, then apply to val/test) ─────────────
    n_feat = min(N_FEATURES, len(common_cols))
    sel_features = _select_features(X_train, y_train, n_feat)
    X_train = X_train[sel_features]
    X_val   = X_val[sel_features]
    X_test  = X_test[sel_features]

    feat_path = os.path.join(MODELS_DIR, "feature_list.json")
    with open(feat_path, "w") as f:
        json.dump(sel_features, f)
    log.info(f"Feature list saved → {feat_path}")

    # ── Scale  (fit ONLY on normal train rows) ────────────────────────────────
    log.info("\nFitting RobustScaler on normal training rows only ...")
    
    # Capture Clipping Bounds for the selected features to use during inference
    # (We re-calculate them here specifically for the selected features)
    Q1 = X_train.quantile(0.25)
    Q3 = X_train.quantile(0.75)
    IQR = Q3 - Q1
    lower_bounds = (Q1 - 3 * IQR).to_dict()
    upper_bounds = (Q3 + 3 * IQR).to_dict()
    
    metadata = {
        "lower_bounds": lower_bounds,
        "upper_bounds": upper_bounds,
        "n_features": n_feat,
        "features": sel_features
    }
    meta_path = os.path.join(MODELS_DIR, "preprocess_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    log.info(f"Preprocessing metadata saved → {meta_path}")

    X_train_normal = X_train[y_train == 0].values
    scaler = RobustScaler()
    scaler.fit(X_train_normal)

    X_train_sc = scaler.transform(X_train.values)
    X_val_sc   = scaler.transform(X_val.values)
    X_test_sc  = scaler.transform(X_test.values)

    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    log.info(f"Scaler saved → {scaler_path}")

    # ── Windowing ─────────────────────────────────────────────────────────────
    log.info(f"\nCreating sliding windows (SEQ_LEN={SEQ_LEN}) ...")
    X_train_seq = _make_sequences(X_train_sc, SEQ_LEN)
    y_train_seq = _seq_labels(y_train.values, SEQ_LEN)

    X_val_seq   = _make_sequences(X_val_sc, SEQ_LEN)
    y_val_seq   = _seq_labels(y_val.values, SEQ_LEN)

    X_test_seq  = _make_sequences(X_test_sc, SEQ_LEN)
    y_test_seq  = _seq_labels(y_test.values, SEQ_LEN)

    log.info(f"  train  → {X_train_seq.shape}  labels {y_train_seq.shape}")
    log.info(f"  val    → {X_val_seq.shape}")
    log.info(f"  test   → {X_test_seq.shape}")

    # ── Save arrays ───────────────────────────────────────────────────────────
    log.info("\nSaving preprocessed arrays ...")
    for name, arr in [
        ("X_train", X_train_seq), ("y_train", y_train_seq),
        ("X_val",   X_val_seq),   ("y_val",   y_val_seq),
        ("X_test",  X_test_seq),  ("y_test",  y_test_seq),
    ]:
        np.save(os.path.join(MODELS_DIR, f"{name}.npy"), arr)
    log.info("✅  Preprocessing complete — all artefacts in models/")

    return (X_train_seq, y_train_seq,
            X_val_seq,   y_val_seq,
            X_test_seq,  y_test_seq)


if __name__ == "__main__":
    run_preprocessing()
