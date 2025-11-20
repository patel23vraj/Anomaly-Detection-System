"""Train LSTM Autoencoder for sequence anomaly detection."""

import argparse
import numpy as np
from pathlib import Path
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from src.utils import set_seed


def load_preprocessed_data(data_dir):
    """Load preprocessed data."""
    data_dir = Path(data_dir)
    X_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")
    return X_train, y_train, X_val, y_val


def build_lstm_autoencoder(window_size, num_features, lstm_units, latent_dim):
    """Build LSTM Autoencoder: Input→LSTM(64)→LSTM(32)→Dense(16)→RepeatVector→LSTM(32)→LSTM(64)→TimeDistributed."""
    # Encoder
    encoder_inputs = layers.Input(shape=(window_size, num_features))
    encoder_lstm1 = layers.LSTM(lstm_units, return_sequences=True)(encoder_inputs)
    encoder_lstm2 = layers.LSTM(lstm_units // 2, return_sequences=False)(encoder_lstm1)
    latent = layers.Dense(latent_dim, activation='relu')(encoder_lstm2)
    
    # Decoder
    decoder_repeat = layers.RepeatVector(window_size)(latent)
    decoder_lstm1 = layers.LSTM(lstm_units // 2, return_sequences=True)(decoder_repeat)
    decoder_lstm2 = layers.LSTM(lstm_units, return_sequences=True)(decoder_lstm1)
    decoder_outputs = layers.TimeDistributed(layers.Dense(num_features))(decoder_lstm2)
    
    autoencoder = models.Model(encoder_inputs, decoder_outputs)
    return autoencoder


def main():
    parser = argparse.ArgumentParser(description="Train LSTM Autoencoder")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="models/lstm_autoencoder")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--lstm-units", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    set_seed(args.seed)
    
    if not args.use_gpu:
        tf.config.set_visible_devices([], 'GPU')
        print("Running on CPU")
    
    print("Loading training data...")
    X_train, y_train, X_val, y_val = load_preprocessed_data(args.input)
    
    window_size = X_train.shape[1]
    num_features = X_train.shape[2]
    
    # Train only on normal data (unsupervised)
    print("Filtering to normal samples for unsupervised training...")
    X_train_normal = X_train[y_train == 0]
    X_val_normal = X_val[y_val == 0]
    print(f"Normal train samples: {len(X_train_normal)}")
    
    print(f"Building LSTM Autoencoder...")
    model = build_lstm_autoencoder(window_size, num_features, args.lstm_units, args.latent_dim)
    
    optimizer = keras.optimizers.Adam(learning_rate=args.learning_rate)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_cb = callbacks.ModelCheckpoint(
        output_dir / "best_model.keras",
        save_best_only=True,
        monitor='val_loss',
        mode='min'
    )
    
    early_stop_cb = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    )
    
    reduce_lr_cb = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )
    
    print(f"Training for {args.epochs} epochs...")
    history = model.fit(
        X_train_normal, X_train_normal,
        validation_data=(X_val_normal, X_val_normal),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[checkpoint_cb, early_stop_cb, reduce_lr_cb],
        verbose=1
    )
    
    model.save(output_dir / "final_model.keras")
    
    # Save training history
    history_dict = {
        "loss": [float(x) for x in history.history['loss']],
        "val_loss": [float(x) for x in history.history['val_loss']],
        "mae": [float(x) for x in history.history['mae']],
        "val_mae": [float(x) for x in history.history['val_mae']],
    }
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(history_dict, f, indent=2)
    
    # Save config
    config = {
        "model_type": "LSTM_Autoencoder",
        "window_size": int(window_size),
        "num_features": int(num_features),
        "lstm_units": args.lstm_units,
        "latent_dim": args.latent_dim,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    
    print("Training complete!")
    print(f"Best validation loss: {min(history.history['val_loss']):.6f}")


if __name__ == "__main__":
    main()