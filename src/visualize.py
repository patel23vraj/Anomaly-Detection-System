"""Visualize time-series with anomalies highlighted."""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_data(data_dir):
    """Load test data."""
    data_dir = Path(data_dir)
    X_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")
    return X_test, y_test


def plot_sequence_with_anomalies(sequence, true_label, pred_label, feature_idx, output_path):
    """Plot single sequence with anomaly highlighting."""
    plt.figure(figsize=(12, 4))
    plt.plot(sequence[:, feature_idx], linewidth=2, label=f'Sensor {feature_idx+1}')
    
    if pred_label == 1:
        plt.axhspan(sequence[:, feature_idx].min(), sequence[:, feature_idx].max(), 
                    alpha=0.2, color='red', label='Predicted Anomaly')
    
    correct = "✓" if true_label == pred_label else "✗"
    title = f"{correct} True: {'Anomaly' if true_label else 'Normal'} | Pred: {'Anomaly' if pred_label else 'Normal'}"
    plt.title(title, fontsize=12, fontweight='bold')
    
    plt.xlabel('Time Step')
    plt.ylabel('Sensor Value')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize time-series with anomalies")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--output", type=str, default="outputs/visualizations")
    parser.add_argument("--num-plots", type=int, default=5)
    parser.add_argument("--feature-idx", type=int, default=0)
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    X_test, y_test = load_data(args.input)
    y_pred = np.load(args.predictions)
    
    print(f"Test samples: {len(X_test)}")
    print(f"Predictions: {len(y_pred)}")
    
    # Select diverse samples
    correct_normal = np.where((y_test == 0) & (y_pred == 0))[0]
    correct_anomaly = np.where((y_test == 1) & (y_pred == 1))[0]
    false_positive = np.where((y_test == 0) & (y_pred == 1))[0]
    false_negative = np.where((y_test == 1) & (y_pred == 0))[0]
    
    selected_indices = []
    
    if len(correct_normal) > 0:
        selected_indices.append(correct_normal[0])
    if len(correct_anomaly) > 0:
        selected_indices.append(correct_anomaly[0])
    if len(false_positive) > 0:
        selected_indices.append(false_positive[0])
    if len(false_negative) > 0:
        selected_indices.append(false_negative[0])
    
    # Fill remaining with random samples
    remaining = args.num_plots - len(selected_indices)
    if remaining > 0:
        all_indices = set(range(len(X_test)))
        available = list(all_indices - set(selected_indices))
        if available:
            additional = np.random.choice(available, min(remaining, len(available)), replace=False)
            selected_indices.extend(additional)
    
    print(f"Plotting {len(selected_indices)} sequences...")
    for i, idx in enumerate(selected_indices):
        output_path = output_dir / f"sequence_{i+1:03d}.png"
        plot_sequence_with_anomalies(
            X_test[idx],
            y_test[idx],
            y_pred[idx],
            args.feature_idx,
            output_path
        )
        print(f"Saved {output_path}")
    
    # Create multi-feature summary plot
    print("Creating multi-feature summary plot...")
    summary_idx = selected_indices[0] if len(selected_indices) > 0 else 0
    
    num_features = min(4, X_test.shape[2])
    fig, axes = plt.subplots(num_features, 1, figsize=(12, 3*num_features))
    if num_features == 1:
        axes = [axes]
    
    for feat_idx in range(num_features):
        axes[feat_idx].plot(X_test[summary_idx][:, feat_idx], linewidth=2)
        axes[feat_idx].set_ylabel(f'Sensor {feat_idx+1}')
        axes[feat_idx].grid(alpha=0.3)
        
        if y_pred[summary_idx] == 1:
            axes[feat_idx].axhspan(
                X_test[summary_idx][:, feat_idx].min(),
                X_test[summary_idx][:, feat_idx].max(),
                alpha=0.2, color='red'
            )
    
    axes[-1].set_xlabel('Time Step')
    
    correct = "✓" if y_test[summary_idx] == y_pred[summary_idx] else "✗"
    title = f"{correct} Multi-Feature View | True: {'Anomaly' if y_test[summary_idx] else 'Normal'} | Pred: {'Anomaly' if y_pred[summary_idx] else 'Normal'}"
    fig.suptitle(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / "multi_feature_summary.png", dpi=150)
    plt.close()
    
    print(f"\nAll visualizations saved to {output_dir}/")


if __name__ == "__main__":
    main()