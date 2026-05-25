# NetGuard AI — LSTM Autoencoder Anomaly Detection

> **Dataset:** CIC-IoT 2023 · **Model:** LSTM Autoencoder · **Target:** Precision / Recall / F1 / Accuracy ≥ 89%

---

## Project Structure

```
New Anomal detection AG/
├── src/
│   ├── config.py        ← ⚙️  Edit dataset paths & hyperparameters here
│   ├── preprocess.py    ← Data cleaning pipeline (9 steps)
│   ├── train.py         ← LSTM Autoencoder training + threshold optimisation
│   ├── evaluate.py      ← Test-set metrics evaluation
│   └── inference.py     ← Inference helper (used by API)
├── api/
│   └── main.py          ← FastAPI backend (simulation SSE, metrics, predict)
├── frontend/
│   ├── index.html       ← Premium dark-mode dashboard
│   ├── style.css        ← Glassmorphism styling
│   └── app.js           ← Chart.js + SSE + controls
├── models/              ← Created automatically during training
│   ├── lstm_autoencoder.keras
│   ├── scaler.pkl
│   ├── threshold.json
│   ├── feature_list.json
│   ├── evaluation_results.json
│   └── *.npy            ← Preprocessed sequences
├── requirements.txt
└── run.bat              ← One-click Windows launcher
```

---

## Quick Start (Windows)

### Option A — Interactive Launcher (easiest)
```bat
double-click  run.bat
```
Then choose **[1] Run FULL pipeline**.

### Option B — Manual Step-by-Step
```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess the dataset  (~5-10 min for 600k rows)
python src/preprocess.py

# 3. Train the LSTM Autoencoder  (~15-30 min on CPU)
python src/train.py

# 4. Evaluate on test set
python src/evaluate.py

# 5. Launch the web dashboard
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **http://127.0.0.1:8000** in your browser.

---

## Configuration (`src/config.py`)

| Parameter | Default | Description |
|---|---|---|
| `TRAIN_CSV` | `…/train.csv` | Training data path |
| `TRAIN_NROWS` | `600_000` | Max rows to load from train.csv |
| `N_FEATURES` | `30` | Number of features selected by MI |
| `SEQ_LEN` | `10` | LSTM sliding window length |
| `LSTM_UNITS` | `128` | Hidden units per LSTM layer |
| `EPOCHS` | `60` | Maximum training epochs |
| `BATCH_SIZE` | `512` | Mini-batch size |

---

## Data Cleaning Steps

1. Strip column-name whitespace
2. Drop non-numeric columns (IPs, MACs)
3. Replace ±Infinity with NaN
4. Drop columns with >50% missing values
5. Median-impute remaining NaN
6. Drop duplicate rows
7. Drop zero-variance columns
8. IQR outlier clipping (±3×IQR per feature)
9. Binary label encoding (0 = Normal, 1 = Anomaly)

---

## Model Architecture

```
Input  (10, 30)
  → LSTM(128, return_seq=True)  → Dropout(0.2)
  → LSTM(64)                    → Dropout(0.2)
  → Dense(32)                     [bottleneck]
  → Dense(64)
  → RepeatVector(10)
  → LSTM(64, return_seq=True)   → Dropout(0.2)
  → LSTM(128, return_seq=True)  → Dropout(0.2)
  → TimeDistributed(Dense(30))
Output (10, 30)
```

**Training strategy:** trained on **normal traffic sequences only**.  
**Threshold:** grid-searched on the labeled validation set to maximise F1 while keeping all metrics ≥ 89%.

---

## Tips to Improve Metrics

- Increase `TRAIN_NROWS` to use more data (needs more RAM)
- Increase `EPOCHS` (early stopping prevents overfitting)
- Increase `LSTM_UNITS` to 256 for more model capacity
- Increase `N_FEATURES` to 40 to retain more information

---

## API Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/` | Dashboard UI |
| GET | `/api/health` | Model status |
| GET | `/api/metrics` | Evaluation results JSON |
| GET | `/api/simulate?speed=1` | SSE live simulation stream |
| POST | `/api/predict` | Single-sample prediction |
| POST | `/api/inject_anomaly?n=5` | Force anomaly events into stream |
| GET | `/api/stats` | Session statistics |
