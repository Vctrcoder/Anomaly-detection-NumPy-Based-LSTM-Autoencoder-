"""
=============================================================
  Training Visualization — Loss Curves
=============================================================
"""

import os, json
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
HISTORY_PATH = os.path.join(MODELS_DIR, "history.json")
OUTPUT_PATH = os.path.join(BASE_DIR, "training_loss.png")

def plot_loss():
    if not os.path.exists(HISTORY_PATH):
        print(f" Error: {HISTORY_PATH} not found. Run training first.")
        return

    with open(HISTORY_PATH, "r") as f:
        history = json.load(f)

    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])

    if not train_loss:
        print(" Error: No training loss found in history.json")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(train_loss, label='Training Loss (MSE)', color='cyan', linewidth=2)
    if val_loss:
        plt.plot(val_loss, label='Validation Loss (MSE)', color='magenta', linestyle='--', linewidth=2)

    plt.title('LSTM Autoencoder Training Progress', fontsize=14, color='black')
    plt.xlabel('Epoch', fontsize=12, color='black')
    plt.ylabel('Loss (MSE)', fontsize=12, color='black')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    
    # Professional light theme styling for printing
    plt.gcf().set_facecolor('white')
    plt.gca().set_facecolor('white')
    plt.gca().tick_params(colors='black')
    for spine in plt.gca().spines.values():
        spine.set_color('black')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, facecolor='white')
    print(f"Training loss plot saved to: {OUTPUT_PATH}")
    plt.show()

if __name__ == "__main__":
    plot_loss()
