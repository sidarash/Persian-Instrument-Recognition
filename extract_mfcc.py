import os
import json
import numpy as np
import librosa
from tqdm import tqdm

from config import (
    OUTPUT_DIR, SAMPLE_RATE, MFCC_N_MFCC, MFCC_N_FFT, MFCC_HOP_LENGTH
)


def compute_mfcc(file_path):
    """Load a wav file and compute its MFCC representation."""
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=MFCC_N_MFCC,
        n_fft=MFCC_N_FFT,
        hop_length=MFCC_HOP_LENGTH
    )
    return mfcc  # shape: (n_mfcc, time_frames)


def process_split(split_name):
    """Compute MFCC for all mixes in a split and save as a single .npy file."""
    split_dir = os.path.join(OUTPUT_DIR, split_name)

    labels_path = os.path.join(split_dir, "labels.json")
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)

    filenames = sorted(labels.keys())  # keep consistent order

    mfcc_list = []
    label_list = []

    for filename in tqdm(filenames, desc=f"Processing {split_name}"):
        file_path = os.path.join(split_dir, filename)
        mfcc = compute_mfcc(file_path)
        mfcc_list.append(mfcc)
        label_list.append(labels[filename])

    # Stack into a single array: (n_samples, n_mfcc, time_frames)
    X = np.stack(mfcc_list)
    y = np.array(label_list)

    print(f"{split_name}: X shape = {X.shape}, y shape = {y.shape}")

    # Save
    np.save(os.path.join(split_dir, "X_mfcc.npy"), X)
    np.save(os.path.join(split_dir, "y_labels.npy"), y)

    print(f"Saved {split_name} MFCC data.\n")


def main():
    for split_name in ["train", "val", "test"]:
        process_split(split_name)

    print("All splits processed.")


if __name__ == "__main__":
    main()