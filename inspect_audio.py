# measure the songs
import librosa
import os

root_dir = "raw_audio"
instruments = ["Kamancheh", "Ney", "Santur", "Setar", "Tar", "Ud"]

for inst in instruments:
    folder_path = os.path.join(root_dir, inst)
    files = [f for f in os.listdir(folder_path) if f.lower().endswith('.mp3')]
    
   
    durations = []
    sample_rates = []
    for f in files[:5]:
        file_path = os.path.join(folder_path, f)
        y, sr = librosa.load(file_path, sr=None)  
        duration = librosa.get_duration(y=y, sr=sr)
        durations.append(duration)
        sample_rates.append(sr)
    
    print(f"{inst}:")
    print(f"  duration_time {[round(d, 2) for d in durations]}")
    print(f"  sample {sample_rates}")
    print()