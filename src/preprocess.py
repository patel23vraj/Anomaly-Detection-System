"""Preprocess time-series data: scale, create windows, split datasets."""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import json
def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)


def load_data(csv_path):
    """Load sensor data from CSV."""
    df = pd.read_csv(csv_path)
    if 'label' not in df.columns:
        raise ValueError("CSV must contain 'label' column")
    
    labels = df['label'].values
    feature_cols = [col for col in df.columns if col not in ['label', 'timestamp']]
    features = df[feature_cols].values
    return features, labels


def create_windows(data, labels, window_size, stride):
    """Create sliding windows. Label as anomaly if ANY point in window is anomaly."""
    num_samples, num_features = data.shape
    windows = []
    window_labels = []
    
    for i in range(0, num_samples - window_size + 1, stride):
        window = data[i:i + window_size]
        window_label = int(np.any(labels[i:i + window_size] == 1))
        windows.append(window)
        window_labels.append(window_label)
    
    return np.array(windows), np.array(window_labels)


def main():
    parser = argparse.ArgumentParser(description="Preprocess time-series data")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="data/processed")
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--test-split", type=float, default=0.1)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-shape", action="store_true")
    
    args = parser.parse_args()
    set_seed(args.seed)
    
    print(f"Loading data from {args.input}...")
    features, labels = load_data(args.input)
    print(f"Loaded {len(features)} samples with {features.shape[1]} features")
    
    print("Scaling features...")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    print(f"Creating windows (size={args.window_size}, stride={args.stride})...")
    X, y = create_windows(features_scaled, labels, args.window_size, args.stride)
    print(f"Created {len(X)} windows")
    
    if args.print_shape:
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        print(f"Anomaly ratio in windows: {y.sum() / len(y):.3f}")
        return
    
    print("Splitting into train/val/test...")
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=args.test_split, random_state=args.seed, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=args.val_split, random_state=args.seed, stratify=y_temp
    )
    
    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_test.npy", y_test)
    
    joblib.dump(scaler, output_dir / "scaler.pkl")
    
    metadata = {
        "window_size": args.window_size,
        "stride": args.stride,
        "num_features": features.shape[1],
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved to {output_dir}/")


if __name__ == "__main__":
    main()