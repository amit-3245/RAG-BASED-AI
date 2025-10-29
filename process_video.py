import os
import subprocess

# Folder path
path = r"C:\Users\as989\OneDrive\Desktop\RAG-BASED AI\Videos"

# Create an output folder for audio
output_folder = os.path.join(path, "audio_output")
os.makedirs(output_folder, exist_ok=True)

# List all .mp4 files
files = [f for f in os.listdir(path) if f.endswith(".mp4")]

print(f"🎬 Found {len(files)} MP4 files.")
for file in files:
    input_file = os.path.join(path, file)
    output_file = os.path.join(output_folder, os.path.splitext(file)[0] + ".mp3")

    print(f"🎧 Converting: {file} → {os.path.basename(output_file)}")

    # Run ffmpeg command
    command = [
        "ffmpeg", "-i", input_file, "-q:a", "0", "-map", "a", output_file
    ]
    subprocess.run(command)

print("\n All videos have been converted to MP3 successfully!")
