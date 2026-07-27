import os
import random
import json
from config import RAW_AUDIO_DIR, INSTRUMENTS, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED
# 2

random.seed(RANDOM_SEED)

def split_files():
    split_data = {"train": {}, "val": {}, "test": {}}
    
    for inst in INSTRUMENTS:
        folder = os.path.join(RAW_AUDIO_DIR, inst)
        files = [f for f in os.listdir(folder) if f.lower().endswith('.mp3')]
        random.shuffle(files)
        
        n = len(files)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        
        split_data["train"][inst] = files[:n_train]
        split_data["val"][inst] = files[n_train:n_train + n_val]
        split_data["test"][inst] = files[n_train + n_val:]
        
        print(f"{inst}: train={len(split_data['train'][inst])}, "
              f"val={len(split_data['val'][inst])}, "
              f"test={len(split_data['test'][inst])}")
    
    # ذخیره برای استفاده در مراحل بعد
    with open("file_splits.json", "w", encoding="utf-8") as f:
        json.dump(split_data, f, ensure_ascii=False, indent=2)
    
    print("\nfile_splits.json ")
    return split_data

if __name__ == "__main__":
    split_files()