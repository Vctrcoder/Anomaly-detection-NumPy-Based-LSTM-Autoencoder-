"""
=============================================================
  CIC-IoT 2023 LSTM Autoencoder — Global Configuration
=============================================================
  Edit the paths and hyperparameters below before running.
"""
import os

# ─── DATASET PATHS ────────────────────────────────────────────────────────────
# Pre-split CSV files from the CIC-IoT 2023 dataset
_DATASET_ROOT = r"C:\Users\User\Documents\VICTOR PROJECT PREP\CICIoT2023\archive (2)\CICIOT23"

TRAIN_CSV      = os.path.join(_DATASET_ROOT, "train", "train.csv")
VALIDATION_CSV = os.path.join(_DATASET_ROOT, "validation", "validation.csv")
TEST_CSV       = os.path.join(_DATASET_ROOT, "test", "test.csv")

# ─── DATA LOADING LIMITS ──────────────────────────────────────────────────────
# Max rows to read from each split (None = read all rows)
# train.csv is ~1.5 GB — 1M rows gives a much richer normal baseline
TRAIN_NROWS      = 2_000_000
VALIDATION_NROWS = 400_000
TEST_NROWS       = 400_000

# ─── DATASET SCHEMA ───────────────────────────────────────────────────────────
LABEL_COLUMN = "label"
BENIGN_LABEL = "BenignTraffic"

# ─── FEATURE SELECTION ────────────────────────────────────────────────────────
N_FEATURES = 55   # Increased to capture more nuanced traffic patterns

# ─── SEQUENCE (LSTM WINDOW) SETTINGS ─────────────────────────────────────────
SEQ_LEN = 10      # Sliding window length for LSTM sequences

# ─── MODEL HYPERPARAMETERS ────────────────────────────────────────────────────
LSTM_UNITS     = 512  # Richer temporal reservoir
DROPOUT_RATE   = 0.2
EPOCHS         = 40   # Reduced limit; Early Stopping will handle the actual cutoff
BATCH_SIZE     = 1024 # Increased for faster training on large data
LEARNING_RATE  = 1e-3

# ─── TARGET METRIC THRESHOLDS ─────────────────────────────────────────────────
MIN_PRECISION = 0.90
MIN_RECALL    = 0.90
MIN_F1        = 0.90
MIN_ACCURACY  = 0.90

# ─── PATHS ────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR   = os.path.join(BASE_DIR, "models")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

RANDOM_STATE = 42
