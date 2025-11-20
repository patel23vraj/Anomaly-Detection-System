"""Generate synthetic multivariate time-series sensor data with labeled anomalies."""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)


def generate_normal_data(num_samples, num_features, seed=42):
    """Generate normal sensor data with sinusoidal patterns."""
    set_seed(seed)
    t = np.linspace(0, 100, num_samples)
    data = np.zeros((num_samples, num_features))
    
    for i in range(num_features):
        freq = 0.1 + i * 0.05
        amplitude = 1.0 + i * 0.2
        phase = np.random.uniform(0, 2 * np.pi)
        signal = amplitude * np.sin(2 * np.pi * freq * t + phase)
        noise = np.random.normal(0, 0.1, num_samples)
        data[:, i] = signal + noise
    
    return data


def inject_anomalies(data, anomaly_ratio, seed=42):
    """Inject anomalies: spikes, drops, and drift."""
    set_seed(seed)
    num_samples, num_features = data.shape
    num_anomalies = int(num_samples * anomaly_ratio)
    
    labels = np.zeros(num_samples, dtype=int)
    anomaly_indices = np.random.choice(num_samples, num_anomalies, replace=False)
    labels[anomaly_indices] = 1
    
    data_copy = data.copy()
    
    for idx in anomaly_indices:
        anomaly_type = np.random.choice(['spike', 'drop', 'drift'])
        affected_features = np.random.choice(num_features, 
                                           size=np.random.randint(1, num_features + 1), 
                                           replace=False)
        
        if anomaly_type == 'spike':
            data_copy[idx, affected_features] += np.random.uniform(3, 6, len(affected_features))
        elif anomaly_type == 'drop':
            data_copy[idx, affected_features] -= np.random.uniform(3, 6, len(affected_features))
        else:  # drift
            window_size = min(50, num_samples - idx)
            drift = np.linspace(0, np.random.uniform(2, 4), window_size)
            for feat in affected_features:
                data_copy[idx:idx + window_size, feat] += drift
    
    return data_copy, labels


def download_nasa_turbofan(output_dir):
    """NASA Turbofan dataset download helper."""
    print("NASA Turbofan Dataset Download")
    print("Visit: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#turbofan")
    print("Download CMAPSSData.zip manually and extract to", output_dir)
    return True


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic sensor data")
    parser.add_argument("--output", type=str, default="data/synthetic_sensors.csv")
    parser.add_argument("--num-samples", type=int, default=10000)
    parser.add_argument("--num-features", type=int, default=10)
    parser.add_argument("--anomaly-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-nasa", action="store_true")
    
    args = parser.parse_args()
    
    if args.download_nasa:
        download_nasa_turbofan(Path(args.output).parent)
        return
    
    print(f"Generating {args.num_samples} samples with {args.num_features} features...")
    normal_data = generate_normal_data(args.num_samples, args.num_features, args.seed)
    
    print(f"Injecting anomalies (ratio={args.anomaly_ratio})...")
    data, labels = inject_anomalies(normal_data, args.anomaly_ratio, args.seed)
    
    feature_names = [f"sensor_{i+1}" for i in range(args.num_features)]
    df = pd.DataFrame(data, columns=feature_names)
    df['label'] = labels
    df['timestamp'] = pd.date_range(start='2024-01-01', periods=args.num_samples, freq='1min')
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    num_anomalies = labels.sum()
    print(f"Generated {args.num_samples} samples with {num_anomalies} anomalies "
          f"({100 * num_anomalies / args.num_samples:.1f}%)")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()