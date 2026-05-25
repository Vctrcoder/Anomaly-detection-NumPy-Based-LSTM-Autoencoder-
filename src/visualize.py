
import os, sys, json, logging, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

# Project imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import MODELS_DIR
from src.model import FastNumpyLSTMAutoencoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

def apply_light_theme(fig, ax):
    """Apply a clean light theme for printing."""
    fig.set_facecolor('white')
    ax.set_facecolor('white')
    ax.tick_params(colors='black', labelsize=10)
    ax.xaxis.label.set_color('black')
    ax.yaxis.label.set_color('black')
    ax.title.set_color('black')
    for spine in ax.spines.values():
        spine.set_color('black')
    if ax.get_legend():
        plt.setp(ax.get_legend().get_texts(), color='black')

def run_visualizations():
    plots_dir = os.path.join(MODELS_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Load Data
    log.info("Loading model and data...")
    model_path = os.path.join(MODELS_DIR, "lstm_autoencoder.pkl")
    if not os.path.exists(model_path):
        log.error("Model not found at models/lstm_autoencoder.pkl")
        return
        
    model = FastNumpyLSTMAutoencoder.load(model_path)
    
    thresh_path = os.path.join(MODELS_DIR, "threshold.json")
    if not os.path.exists(thresh_path):
        log.error("Threshold not found. Run training/evaluation first.")
        return
    with open(thresh_path) as f:
        threshold = json.load(f)["threshold"]
        
    X_test_path = os.path.join(MODELS_DIR, "X_test.npy")
    y_test_path = os.path.join(MODELS_DIR, "y_test.npy")
    if not os.path.exists(X_test_path) or not os.path.exists(y_test_path):
        log.error("Test data (.npy) not found in models/.")
        return
        
    X_test = np.load(X_test_path)
    y_test = np.load(y_test_path)
    
    feat_path = os.path.join(MODELS_DIR, "feature_list.json")
    if os.path.exists(feat_path):
        with open(feat_path) as f:
            features = json.load(f)
    else:
        features = [f"Feature_{i}" for i in range(X_test.shape[2])]

    # 2. Inference
    max_samples = 100000
    if len(X_test) > max_samples:
        log.info(f"Capping inference at {max_samples} samples for visualization speed...")
        X_test_sub = X_test[:max_samples]
        y_test_sub = y_test[:max_samples]
    else:
        X_test_sub = X_test
        y_test_sub = y_test

    log.info(f"Running inference on {len(X_test_sub)} samples...")
    X_pred = model.predict(X_test_sub)
    errors_per_sample = np.mean(np.abs(X_pred - X_test_sub), axis=(1, 2))
    y_pred = (errors_per_sample >= threshold).astype(int)

    # Use subsampled data for the rest of the script
    X_test = X_test_sub
    y_test = y_test_sub

    # --- Standard Plots ---
    
    # 1. AUC-ROC
    log.info("Plotting AUC-ROC...")
    fpr, tpr, _ = roc_curve(y_test, errors_per_sample)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='#f28e2b', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    ax.plot([0, 1], [0, 1], color='#4e79a7', lw=2, linestyle='--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC)')
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    apply_light_theme(fig, ax)
    plt.savefig(os.path.join(plots_dir, "auc_roc_curve.png"), dpi=300)
    plt.close()

    # 2. Precision-Recall
    log.info("Plotting Precision-Recall...")
    precision, recall, _ = precision_recall_curve(y_test, errors_per_sample)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color='#76b7b2', lw=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.grid(alpha=0.2)
    apply_light_theme(fig, ax)
    plt.savefig(os.path.join(plots_dir, "precision_recall_curve.png"), dpi=300)
    plt.close()

    # 3. Confusion Matrix
    log.info("Plotting Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    try:
        import seaborn as sns
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Anomaly'], yticklabels=['Normal', 'Anomaly'], ax=ax)
    except ImportError:
        # Fallback to matplotlib matshow
        cax = ax.matshow(cm, cmap='Blues')
        fig.colorbar(cax)
        for (i, j), z in np.ndenumerate(cm):
            ax.text(j, i, f'{z}', ha='center', va='center', color='black', fontweight='bold')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Normal', 'Anomaly'])
        ax.set_yticklabels(['Normal', 'Anomaly'])
        ax.xaxis.set_ticks_position('bottom')
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    apply_light_theme(fig, ax)
    plt.savefig(os.path.join(plots_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # 4. Model Performance Bar Chart
    log.info("Plotting Performance Bar Chart...")
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1-Score': f1_score(y_test, y_pred, zero_division=0)
    }
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2']
    bars = ax.bar(metrics.keys(), metrics.values(), color=colors)
    ax.set_ylim(0, 1.1)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02, f'{height:.2f}', ha='center', fontweight='bold', color='black')
    ax.set_title('Model Performance Metrics')
    ax.set_ylabel('Score')
    apply_light_theme(fig, ax)
    plt.savefig(os.path.join(plots_dir, "performance_bar_chart.png"), dpi=300)
    plt.close()

    # --- Explainability Plots (SHAP or Reconstruction Error Proxy) ---
    try:
        import shap
        log.info("SHAP library detected. Starting SHAP analysis...")
        
        n_shap = 50 
        rng = np.random.default_rng(42)
        idx_normal = np.where(y_test == 0)[0]
        idx_anomaly = np.where(y_test == 1)[0]
        s_n = min(n_shap // 2, len(idx_normal))
        s_a = min(n_shap // 2, len(idx_anomaly))
        idx = np.concatenate([rng.choice(idx_normal, s_n, replace=False), rng.choice(idx_anomaly, s_a, replace=False)])
        
        X_shap_raw = X_test[idx]
        X_background = np.median(X_test[:500], axis=0).reshape(1, 10, -1)
        
        def model_func(X_flat):
            X_s = X_flat.reshape(-1, 10, X_test.shape[2])
            X_p = model.predict(X_s)
            return np.mean(np.abs(X_p - X_s), axis=(1, 2))

        flat_feature_names = []
        for t in range(10):
            for f in features:
                flat_feature_names.append(f"{f}_t-{9-t}")

        X_shap_flat = X_shap_raw.reshape(len(idx), -1)
        X_background_flat = X_background.reshape(1, -1)
        
        explainer = shap.KernelExplainer(model_func, X_background_flat)
        shap_values = explainer.shap_values(X_shap_flat)
        
        # 5. Beeswarm
        plt.figure(figsize=(12, 10))
        shap.summary_plot(shap_values, X_shap_flat, feature_names=flat_feature_names, show=False, max_display=20)
        plt.title("SHAP Beeswarm Summary", color='black', pad=20)
        plt.gcf().set_facecolor('white')
        plt.savefig(os.path.join(plots_dir, "shap_beeswarm.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # 6. Bar Plot
        abs_shap = np.abs(shap_values).reshape(len(idx), 10, -1)
        agg_shap = np.mean(np.mean(abs_shap, axis=0), axis=0)
        feat_imp = pd.Series(agg_shap, index=features).sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(10, 12))
        sns.barplot(x=feat_imp.values, y=feat_imp.index, palette="viridis", ax=ax)
        ax.set_title("SHAP Feature Importance")
        apply_light_theme(fig, ax)
        plt.savefig(os.path.join(plots_dir, "shap_feature_importance.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # 7. Waterfall
        high_err_idx = np.argmax(model_func(X_shap_flat))
        exp = shap.Explanation(values=shap_values[high_err_idx], base_values=explainer.expected_value, data=X_shap_flat[high_err_idx], feature_names=flat_feature_names)
        plt.figure(figsize=(12, 8))
        shap.plots.waterfall(exp, max_display=15, show=False)
        plt.gcf().set_facecolor('white')
        plt.savefig(os.path.join(plots_dir, "shap_waterfall.png"), dpi=300, bbox_inches='tight')
        plt.close()

    except (ImportError, Exception) as e:
        log.warning(f"SHAP analysis unavailable ({e}). Generating high-quality Reconstruction Error Proxy plots...")
        
        # In Autoencoders, per-feature reconstruction error IS the contribution to the anomaly score.
        # X_test, X_pred shape: (N, 10, 45)
        recon_error_per_feat = np.abs(X_pred - X_test) # (N, 10, 45)
        
        # 5. Proxy Beeswarm (Distribution of errors per feature)
        log.info("Plotting Proxy Beeswarm...")
        feat_errors = np.mean(recon_error_per_feat, axis=1)
        mean_errors = np.mean(feat_errors, axis=0)
        top_indices = np.argsort(mean_errors)[-15:] # Top 15 features
        
        top_feat_names = [features[i] for i in top_indices]
        top_feat_data = feat_errors[:, top_indices]
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.violinplot(data=pd.DataFrame(top_feat_data, columns=top_feat_names), orient='h', palette='magma', ax=ax, inner="quart")
        ax.set_title("Explainability Summary (Feature Reconstruction Error Distribution)")
        ax.set_xlabel("Reconstruction Error (MAE)")
        apply_light_theme(fig, ax)
        plt.savefig(os.path.join(plots_dir, "shap_beeswarm.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # 6. Proxy Feature Importance Bar Plot
        log.info("Plotting Proxy Importance...")
        feat_imp = pd.Series(mean_errors, index=features).sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(10, 12))
        sns.barplot(x=feat_imp.values, y=feat_imp.index, palette="flare", ax=ax)
        ax.set_title("Feature Importance (Global Mean Reconstruction Error)")
        ax.set_xlabel("Mean Absolute Error")
        apply_light_theme(fig, ax)
        plt.savefig(os.path.join(plots_dir, "shap_feature_importance.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # 7. Proxy Waterfall Plot (Local explanation for a high-error sample)
        log.info("Plotting Proxy Waterfall...")
        high_err_idx = np.argmax(errors_per_sample)
        sample_error = recon_error_per_feat[high_err_idx] # (10, 45)
        # Aggregate over time steps
        sample_feat_error = np.mean(sample_error, axis=0)
        sample_imp = pd.Series(sample_feat_error, index=features).sort_values(ascending=False).head(15)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        # Cumulative/Waterfall style bar chart
        colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(sample_imp)))
        ax.barh(sample_imp.index[::-1], sample_imp.values[::-1], color=colors)
        ax.set_title(f"Local Explanation for Anomaly (Sample #{high_err_idx})")
        ax.set_xlabel("Contribution to Anomaly Score (Feature Error)")
        apply_light_theme(fig, ax)
        plt.savefig(os.path.join(plots_dir, "shap_waterfall.png"), dpi=300, bbox_inches='tight')
        plt.close()

    log.info(f"All visualizations saved to: {plots_dir}")

if __name__ == "__main__":
    run_visualizations()
