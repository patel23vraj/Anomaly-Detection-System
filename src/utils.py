"""Utility functions for reproducibility and model management."""

import numpy as np
import tensorflow as tf
import random
import os
from pathlib import Path


def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'


def get_model_size(model_path):
    """Get model size in MB."""
    path = Path(model_path)
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    elif path.is_dir():
        return sum(f.stat().st_size for f in path.rglob('*') if f.is_file()) / (1024 * 1024)
    return 0


def print_training_summary(history, model_name="Model"):
    """Print training summary."""
    if hasattr(history, 'history'):
        history = history.history
    print(f"\n{model_name} Training Summary")
    print(f"Final Training Loss: {history['loss'][-1]:.6f}")
    print(f"Final Validation Loss: {history['val_loss'][-1]:.6f}")
    print(f"Best Validation Loss: {min(history['val_loss']):.6f}")


def check_gpu_availability():
    """Check GPU availability."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"GPU Available: {len(gpus)} device(s)")
        return True
    print("No GPU detected, using CPU")
    return False


def estimate_runtime(num_samples, num_epochs, batch_size, device='cpu'):
    """Estimate training runtime in minutes."""
    steps_per_epoch = num_samples / batch_size
    time_per_step = 0.01 if device == 'gpu' else 0.1
    return (steps_per_epoch * num_epochs * time_per_step) / 60


def format_metric(value, metric_name):
    """Format metric for display."""
    return f"{value:.6f}" if 'loss' in metric_name.lower() else f"{value:.4f}"