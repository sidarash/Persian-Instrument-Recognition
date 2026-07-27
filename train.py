import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall, AUC
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from config import OUTPUT_DIR, INSTRUMENTS
from model import build_model


def load_split(split_name):
    """Load MFCC features and labels for a given split, and reshape for Conv2D."""
    split_dir = os.path.join(OUTPUT_DIR, split_name)

    X = np.load(os.path.join(split_dir, "X_mfcc.npy"))
    y = np.load(os.path.join(split_dir, "y_labels.npy"))

    # Add channel dimension: (n_samples, 40, 259) -> (n_samples, 40, 259, 1)
    X = X[..., np.newaxis]

    return X, y


def compute_class_weights(y_train):
    """
    Compute per-instrument class weights, similar to the Blaszke et al. paper.
    Instruments that appear less often get a higher weight.
    """
    n_samples = y_train.shape[0]
    weights = {}

    for i, instrument in enumerate(INSTRUMENTS):
        positive_count = np.sum(y_train[:, i])
        frequency = positive_count / n_samples
        weights[instrument] = frequency
        print(f"  {instrument}: {int(positive_count)} positive samples "
              f"({frequency*100:.1f}%)")

    return weights


def main():
    print("Loading data...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}, y_val shape: {y_val.shape}")

    print("\nClass distribution in training set:")
    compute_class_weights(y_train)

    print("\nBuilding model...")
    input_shape = X_train.shape[1:]  # (40, 259, 1)
    model = build_model(input_shape)

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='mse',
        metrics=[Precision(name='precision'),
                 Recall(name='recall'),
                 AUC(name='auc')]
    )

    callbacks = [
        EarlyStopping(
            monitor='val_auc',
            mode='max',
            patience=10,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath='best_model.keras',
            monitor='val_auc',
            mode='max',
            save_best_only=True
        )
    ]

    print("\nStarting training...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    print("\nTraining complete. Best model saved to best_model.keras")


if __name__ == "__main__":
    main()