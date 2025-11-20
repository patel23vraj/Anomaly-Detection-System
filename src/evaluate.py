"""Evaluate trained models on test data and compute metrics."""

import argparse
import numpy as np
from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, classification_report
# import tensorflow as tf
def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)


def load_preprocessed_data(data_dir):
    """Load test data."""
    data_dir = Path(data_dir)
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")
    return X_test, y_test


def flatten_windows(X):
    """Flatten windowed data."""
    return X.reshape(X.shape[0], -1)


def compute_reconstruction_error(model, X):
    """Compute MSE reconstruction error for each sample."""
    X_pred = model.predict(X, verbose=0)
    mse = np.mean(np.square(X - X_pred), axis=(1, 2))
    return mse


def find_optimal_threshold(errors, y_true):
    """Find threshold that maximizes F1 score."""
    thresholds = np.percentile(errors, np.linspace(50, 99, 50))
    best_f1 = 0
    best_threshold = thresholds[0]
    
    for threshold in thresholds:
        y_pred = (errors > threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold


def plot_confusion_matrix(y_true, y_pred, output_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Anomaly'],
                yticklabels=['Normal', 'Anomaly'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_roc_curve(y_true, y_scores, output_path):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def evaluate_isolation_forest(model_path, X_test, y_test, output_dir):
    """Evaluate IsolationForest model."""
    print("Loading IsolationForest model...")
    model = joblib.load(model_path)
    
    X_test_flat = flatten_windows(X_test)
    predictions = model.predict(X_test_flat)
    y_pred = (predictions == -1).astype(int)  # Convert -1/1 to 0/1
    
    scores = model.score_samples(X_test_flat)
    y_scores = -scores  # Negative for ROC
    
    return y_pred, y_scores


def evaluate_lstm_autoencoder(model_path, X_test, y_test, output_dir, threshold=None):
    """Evaluate LSTM Autoencoder model."""
    print("Loading LSTM Autoencoder model...")
    model_dir = Path(model_path)
    
    if (model_dir / "best_model.keras").exists():
        model = tf.keras.models.load_model(model_dir / "best_model.keras")
    else:
        model = tf.keras.models.load_model(model_dir / "final_model.keras")
    
    print("Computing reconstruction errors...")
    errors = compute_reconstruction_error(model, X_test)
    
    if threshold is None:
        print("Finding optimal threshold...")
        threshold = find_optimal_threshold(errors, y_test)
        print(f"Optimal threshold: {threshold:.6f}")
    
    y_pred = (errors > threshold).astype(int)
    y_scores = errors
    
    with open(output_dir / "threshold.txt", "w") as f:
        f.write(f"{threshold}\n")
    
    return y_pred, y_scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-type", type=str, required=True, choices=['isolation_forest', 'lstm_autoencoder'])
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="outputs/evaluation")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    set_seed(args.seed)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading test data...")
    X_test, y_test = load_preprocessed_data(args.input)
    print(f"Test samples: {len(X_test)}")
    print(f"Test anomalies: {y_test.sum()} ({100*y_test.sum()/len(y_test):.1f}%)")
    
    if args.model_type == 'isolation_forest':
        y_pred, y_scores = evaluate_isolation_forest(args.model_path, X_test, y_test, output_dir)
    else:
        raise ImportError("TensorFlow not available for LSTM evaluation")
    
    print("\nComputing metrics...")
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_scores)
    
    print(f"\n{'='*50}")
    print(f"EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC AUC:   {auc:.4f}")
    print(f"{'='*50}\n")
    
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly']))
    
    metrics = {
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "model_type": args.model_type,
        "test_samples": int(len(y_test)),
        "test_anomalies": int(y_test.sum())
    }
    
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    np.save(output_dir / "predictions.npy", y_pred)
    np.save(output_dir / "scores.npy", y_scores)
    np.save(output_dir / "y_test.npy", y_test)
    
    plot_confusion_matrix(y_test, y_pred, output_dir / "confusion_matrix.png")
    plot_roc_curve(y_test, y_scores, output_dir / "roc_curve.png")
    
    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    main()