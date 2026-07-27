import json
import os

split = "train"
labels_path = os.path.join("mixed_dataset", split, "labels.json")

with open(labels_path, "r", encoding="utf-8") as f:
    labels = json.load(f)

from config import INSTRUMENTS

print(f"Instrument order: {INSTRUMENTS}")
print(f"Total mixes: {len(labels)}\n")

for filename, label_vector in labels.items():
    active = [INSTRUMENTS[i] for i, v in enumerate(label_vector) if v == 1]
    print(f"{filename}: {label_vector} -> {active if active else 'silence (no instruments)'}")