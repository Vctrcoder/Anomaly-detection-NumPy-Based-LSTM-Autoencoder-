"""
=============================================================
  Pure-NumPy LSTM Autoencoder (Reservoir Paradigm)
=============================================================
  Since standard deep learning frameworks (TensorFlow/PyTorch)
  have C++ DLL issues on your Windows Python 3.14 setup, 
  this implements a robust LSTM autoencoder using purely NumPy 
  and Scikit-Learn.

  To prevent the exorbitant training times of raw backpropagation 
  through time (BPTT), it uses the "Extreme Learning Machine"
  (or Reservoir Computing) paradigm:
    1. A fixed, randomly-initialized LSTM module acts as the encoder.
    2. It captures the temporal dependencies of the time-series window.
    3. A fast, highly-optimized MLP serves as the Decoder to reconstruct 
       the sequence from the temporal bottleneck.
"""

import numpy as np
import logging
from scipy.special import expit
from sklearn.neural_network import MLPRegressor
import joblib
import copy

log = logging.getLogger(__name__)

class FastNumpyLSTMAutoencoder:
    def __init__(self, seq_len, n_features, hidden_size=128):
        self.seq_len = seq_len
        self.n_features = n_features
        self.hidden_size = hidden_size
        
        # Initialize fixed Recurrent weights (Xavier/Glorot + Orthogonal-like stabilization)
        np.random.seed(42)
        gain = np.sqrt(2.0 / (n_features + hidden_size))
        # Input weights
        self.W = np.random.randn(n_features, 4 * hidden_size) * gain
        
        # Recurrent weights: Use a stable initialization for all 4 gates
        # We want (hidden_size, 4 * hidden_size)
        self.U = np.zeros((hidden_size, 4 * hidden_size))
        for i in range(4):
            q, _ = np.linalg.qr(np.random.randn(hidden_size, hidden_size))
            self.U[:, i*hidden_size:(i+1)*hidden_size] = q * 1.1
        
        self.b = np.zeros(4 * hidden_size)
        
        # The neural decoder - Enhanced capacity for complex IoT traffic
        self.decoder = MLPRegressor(
            hidden_layer_sizes=(1024, 2048, 1024, 512), # Significantly increased capacity
            activation='relu',
            solver='adam',
            alpha=1e-4,        # L2 penalty
            max_iter=300,      # More iterations
            batch_size=1024,
            random_state=42,
            early_stopping=False, # partial_fit doesn't support this
            validation_fraction=0.1
        )

    def _lstm_forward(self, X):
        batch_size = X.shape[0]
        h = np.zeros((batch_size, self.hidden_size))
        c = np.zeros((batch_size, self.hidden_size))
        
        for t in range(self.seq_len):
            x_t = X[:, t, :]
            # Linear transformations
            z = np.dot(x_t, self.W) + np.dot(h, self.U) + self.b
            
            # Split into gates
            i_g = z[:, :self.hidden_size]
            f_g = z[:, self.hidden_size:2*self.hidden_size]
            o_g = z[:, 2*self.hidden_size:3*self.hidden_size]
            c_g = z[:, 3*self.hidden_size:]
            
            # Activations
            i = expit(i_g)
            f = expit(f_g)
            o = expit(o_g)
            g = np.tanh(c_g)
            
            # Cell and Hidden State updates
            c = f * c + i * g
            h = o * np.tanh(c)
            
        return h

    def fit(self, X, X_val=None, epochs=50, batch_size=512, patience=7, min_delta=1e-5):
        self.history = {"train_loss": [], "val_loss": []}
        
        # 1. Extract bottleneck using LSTM properties
        log.info(f"Extracting temporal bottleneck for {len(X)} sequences...")
        H = self._lstm_forward(X)
        X_flat = X.reshape(X.shape[0], -1)
        
        H_val = None
        X_val_flat = None
        if X_val is not None:
            log.info(f"Extracting temporal bottleneck for {len(X_val)} validation sequences...")
            H_val = self._lstm_forward(X_val)
            X_val_flat = X_val.reshape(X_val.shape[0], -1)

        # 2. Manual training loop with partial_fit for loss tracking
        log.info(f"Training Decoder with partial_fit for {epochs} epochs...")
        n_samples = H.shape[0]
        
        best_val_loss = float('inf')
        best_decoder = None
        wait = 0
        
        for epoch in range(epochs):
            # Shuffle
            indices = np.random.permutation(n_samples)
            H_shuffled = H[indices]
            X_shuffled = X_flat[indices]
            
            epoch_loss = 0
            n_batches = 0
            
            for i in range(0, n_samples, batch_size):
                H_batch = H_shuffled[i:i+batch_size]
                X_batch = X_shuffled[i:i+batch_size]
                
                self.decoder.partial_fit(H_batch, X_batch)
                
                # Calculate batch loss (MSE)
                preds_batch = self.decoder.predict(H_batch)
                batch_loss  = np.mean((preds_batch - X_batch)**2)
                epoch_loss += batch_loss
                n_batches  += 1
            
            avg_train_loss = epoch_loss / n_batches
            self.history["train_loss"].append(float(avg_train_loss))
            
            log_msg = f"Epoch {epoch+1}/{epochs} - loss: {avg_train_loss:.6f}"
            
            if X_val_flat is not None:
                preds_val = self.decoder.predict(H_val)
                avg_val_loss = np.mean((preds_val - X_val_flat)**2)
                self.history["val_loss"].append(float(avg_val_loss))
                log_msg += f" - val_loss: {avg_val_loss:.6f}"
                
                # Early Stopping Logic
                if avg_val_loss < best_val_loss - min_delta:
                    best_val_loss = avg_val_loss
                    best_decoder = copy.deepcopy(self.decoder)
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        log.info(f"\n[Early Stopping] Triggered at epoch {epoch+1}. Restoring best weights.")
                        self.decoder = best_decoder
                        break
            
            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == epochs:
                log.info(log_msg)
                log.info(log_msg)

    def predict(self, X):
        n_samples = X.shape[0]
        preds = np.zeros((n_samples, self.seq_len, self.n_features), dtype=np.float32)
        batch_size_chunk = 50000
        
        for i in range(0, n_samples, batch_size_chunk):
            X_batch = X[i:i+batch_size_chunk]
            
            # 1. Forward through LSTM
            H = self._lstm_forward(X_batch)
            
            # 2. Predict flattened outputs using Decoder
            X_flat_pred = self.decoder.predict(H)
            
            # 3. Restore sequence shape
            preds[i:i+batch_size_chunk] = X_flat_pred.reshape(X_batch.shape[0], self.seq_len, self.n_features)
            
        return preds
        
    def save(self, path):
        joblib.dump({
            "seq_len": self.seq_len,
            "n_features": self.n_features,
            "hidden_size": self.hidden_size,
            "W": self.W,
            "U": self.U,
            "b": self.b,
            "decoder": self.decoder,
            "history": getattr(self, "history", {})
        }, path)
        
    @classmethod
    def load(cls, path):
        data = joblib.load(path)
        inst = cls(data["seq_len"], data["n_features"], data["hidden_size"])
        inst.W = data["W"]
        inst.U = data["U"]
        inst.b = data["b"]
        inst.decoder = data["decoder"]
        return inst
