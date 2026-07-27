import os
import json
import random
import numpy as np
import librosa
import soundfile as sf

from config import (
    RAW_AUDIO_DIR, OUTPUT_DIR, INSTRUMENTS, SAMPLE_RATE,
    SEGMENT_LENGTH, SILENCE_THRESHOLD_DB, GAIN_RANGE_DB,
    N_MIXES_TRAIN, N_MIXES_VAL, N_MIXES_TEST, RANDOM_SEED
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def load_random_segment(file_path):
    """Load an audio file and return a random fixed-length segment from it."""
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    if len(y) <= SEGMENT_LENGTH:
        # If file is shorter than segment length, pad with silence
        padded = np.zeros(SEGMENT_LENGTH)
        padded[:len(y)] = y
        return padded

    # Pick a random starting point to crop from
    max_start = len(y) - SEGMENT_LENGTH
    start = random.randint(0, max_start)
    return y[start:start + SEGMENT_LENGTH]


def apply_random_gain(signal, gain_range_db=GAIN_RANGE_DB):
    """Apply a random gain (in dB) to the signal."""
    gain_db = random.uniform(*gain_range_db)
    gain_linear = 10 ** (gain_db / 20)
    return signal * gain_linear


def get_db_level(signal):
    """Compute the dB level of a signal (based on RMS)."""
    rms = np.sqrt(np.mean(signal ** 2))
    if rms == 0:
        return -np.inf
    return 20 * np.log10(rms)


def create_one_mix(instrument_files):
    n_instruments = random.randint(0, len(INSTRUMENTS))
    chosen_instruments = random.sample(INSTRUMENTS, n_instruments)

    mix_signal = np.zeros(SEGMENT_LENGTH)
    label_vector = [0] * len(INSTRUMENTS)
    source_files = {}  # <-- new: track which file was used for each instrument

    for inst in chosen_instruments:
        files = instrument_files[inst]
        if not files:
            continue

        chosen_file = random.choice(files)
        file_path = os.path.join(RAW_AUDIO_DIR, inst, chosen_file)

        segment = load_random_segment(file_path)
        segment = apply_random_gain(segment)

        if get_db_level(segment) < SILENCE_THRESHOLD_DB:
            continue

        mix_signal += segment
        idx = INSTRUMENTS.index(inst)
        label_vector[idx] = 1
        source_files[inst] = chosen_file  # <-- new

    max_val = np.max(np.abs(mix_signal))
    if max_val > 1.0:
        mix_signal = mix_signal / max_val

    return mix_signal, label_vector, source_files  # <-- changed


def build_split(split_name, n_mixes, file_splits):
    instrument_files = file_splits[split_name]

    split_output_dir = os.path.join(OUTPUT_DIR, split_name)
    os.makedirs(split_output_dir, exist_ok=True)

    labels = {}
    sources = {}  # <-- new

    for i in range(n_mixes):
        mix_signal, label_vector, source_files = create_one_mix(instrument_files)  # <-- changed

        filename = f"mix_{i:05d}.wav"
        file_path = os.path.join(split_output_dir, filename)
        sf.write(file_path, mix_signal, SAMPLE_RATE)

        labels[filename] = label_vector
        sources[filename] = source_files  # <-- new

        if (i + 1) % 500 == 0:
            print(f"  {split_name}: {i + 1}/{n_mixes} mixes created")

    labels_path = os.path.join(split_output_dir, "labels.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    sources_path = os.path.join(split_output_dir, "sources.json")  # <-- new
    with open(sources_path, "w", encoding="utf-8") as f:  # <-- new
        json.dump(sources, f, ensure_ascii=False, indent=2)  # <-- new

    print(f"{split_name} complete: {n_mixes} mixes in {split_output_dir}")

def main():
    with open("file_splits.json", "r", encoding="utf-8") as f:
        file_splits = json.load(f)

    print("Building train mixes...")
    build_split("train", N_MIXES_TRAIN, file_splits)

    print("\nBuilding val mixes...")
    build_split("val", N_MIXES_VAL, file_splits)

    print("\nBuilding test mixes...")
    build_split("test", N_MIXES_TEST, file_splits)

    print("\nAll done.")


if __name__ == "__main__":
    main()