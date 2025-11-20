"""Train IsolationForest baseline for anomaly detection."""

import argparse
import numpy as np
from pathlib import Path
from sklearn.ensemble import IsolationForest
import joblib
import json
def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)


def load_preprocessed_data(data_dir):
    """Load preprocessed training data."""
    X_train = np.load(Path(data_dir) / "X_train.npy")
    y_train = np.load(Path(data_dir) / "y_train.npy")
    return X_train, y_train


def flatten_windows(X):
    """Flatten windowed data for IsolationForest."""
    return X.reshape(X.shape[0], -1)


def main():
    parser = argparse.ArgumentParser(description="Train IsolationForest")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="models/isolation_forest.pkl")
    parser.add_argument("--contamination", type=float, default=0.05)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    set_seed(args.seed)
    
    print("Loading training data...")
    X_train, y_train = load_preprocessed_data(args.input)
    print(f"X_train shape: {X_train.shape}")
    
    print("Flattening windows for IsolationForest...")
    X_train_flat = flatten_windows(X_train)
    print(f"Flattened shape: {X_train_flat.shape}")
    
    print(f"Training IsolationForest (n_estimators={args.n_estimators}, contamination={args.contamination})...")
    model = IsolationForest(
        n_estimators=args.n_estimators,
        contamination=args.contamination,
        random_state=args.seed,
        n_jobs=-1
    )
    
    model.fit(X_train_flat)
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    print(f"Model saved to {output_path}")
    
    config = {
        "model_type": "IsolationForest",
        "n_estimators": args.n_estimators,
        "contamination": args.contamination,
        "seed": args.seed,
        "input_shape": X_train_flat.shape[1]
    }
    config_path = output_path.parent / f"{output_path.stem}_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    
    print("Training complete!")


if __name__ == "__main__":
    main()