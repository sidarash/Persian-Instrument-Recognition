# counting the file number
import os

root_dir = "raw_audio"

for folder in sorted(os.listdir(root_dir)):
    folder_path = os.path.join(root_dir, folder)
    if os.path.isdir(folder_path):
        files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.mp3', '.wav'))]
        print(f"{folder}: {len(files)} file")
        if files:
            print(f" file_name {files[0]}")