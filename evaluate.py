import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from config import OUTPUT_DIR, INSTRUMENTS


def load_split(split_name):
    """Load MFCC features and labels for a given split, and reshape for Conv2D."""
    split_dir = os.path.join(OUTPUT_DIR, split_name)
    X = np.load(os.path.join(split_dir, "X_mfcc.npy"))
    y = np.load(os.path.join(split_dir, "y_labels.npy"))
    X = X[..., np.newaxis]
    return X, y


def main():
    print("Loading test data...")
    X_test, y_test = load_split("test")
    print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

    print("\nLoading trained model...")
    model = tf.keras.models.load_model("best_model.keras")

    print("\nRunning predictions on test set...")
    y_pred_proba = model.predict(X_test, batch_size=32)

    # Convert probabilities to binary predictions using 0.5 threshold
    y_pred = (y_pred_proba >= 0.5).astype(int)

    print("\n" + "=" * 60)
    print("Per-instrument results (Test set)")
    print("=" * 60)

    results = []
    for i, instrument in enumerate(INSTRUMENTS):
        y_true_i = y_test[:, i]
        y_pred_i = y_pred[:, i]
        y_proba_i = y_pred_proba[:, i]

        precision = precision_score(y_true_i, y_pred_i, zero_division=0)
        recall = recall_score(y_true_i, y_pred_i, zero_division=0)
        f1 = f1_score(y_true_i, y_pred_i, zero_division=0)
        auc = roc_auc_score(y_true_i, y_proba_i)

        results.append({
            "instrument": instrument,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": auc
        })

        print(f"{instrument:12s} | Precision: {precision:.3f} | Recall: {recall:.3f} | "
              f"F1: {f1:.3f} | AUC: {auc:.3f}")

    print("=" * 60)

    # Overall averages
    avg_precision = np.mean([r["precision"] for r in results])
    avg_recall = np.mean([r["recall"] for r in results])
    avg_f1 = np.mean([r["f1"] for r in results])
    avg_auc = np.mean([r["auc"] for r in results])

    print(f"{'AVERAGE':12s} | Precision: {avg_precision:.3f} | Recall: {avg_recall:.3f} | "
          f"F1: {avg_f1:.3f} | AUC: {avg_auc:.3f}")


if __name__ == "__main__":
    main()