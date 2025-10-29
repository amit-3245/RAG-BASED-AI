import os
import speech_recognition as sr
from pydub import AudioSegment

# ----------------------------
#  Paths
# ----------------------------
audio_folder = r"C:\Users\as989\OneDrive\Desktop\RAG-BASED AI\Videos\audio_output"
output_folder = "transcripts"

#  Path to FFmpeg executable (update if needed)
AudioSegment.converter = r"C:\Users\as989\AppData\Local\ffmpegio\ffmpeg-downloader\ffmpeg\bin\ffmpeg.exe"

# ----------------------------
#  Setup
# ----------------------------
os.makedirs(output_folder, exist_ok=True)
recognizer = sr.Recognizer()

# ----------------------------
#  Function to split long audio
# ----------------------------
def split_audio(audio_path, chunk_length_ms=60 * 1000):  # 1 minute
    sound = AudioSegment.from_file(audio_path)
    chunks = []
    for i in range(0, len(sound), chunk_length_ms):
        chunk = sound[i:i + chunk_length_ms]
        chunk_path = f"{os.path.splitext(audio_path)[0]}_chunk{i//chunk_length_ms}.wav"
        chunk.export(chunk_path, format="wav")
        chunks.append(chunk_path)
    return chunks

# ----------------------------
#  Get all MP3 files
# ----------------------------
audio_files = [f for f in os.listdir(audio_folder) if f.endswith(".mp3")]
print(f"\n Found {len(audio_files)} audio files in folder.\n")

# ----------------------------
#  Process each audio file
# ----------------------------
for file in audio_files:
    try:
        mp3_path = os.path.join(audio_folder, file)
        wav_path = os.path.join(audio_folder, os.path.splitext(file)[0] + ".wav")
        text_file = os.path.join(output_folder, os.path.splitext(file)[0] + ".txt")

        if os.path.exists(text_file):
            print(f" Skipping (already processed): {file}")
            continue

        print(f"\n Converting {file} → WAV...")
        AudioSegment.from_mp3(mp3_path).export(wav_path, format="wav")

        print(f" Splitting and Processing: {file}")
        chunks = split_audio(wav_path)
        full_text = ""

        for i, chunk_path in enumerate(chunks):
            with sr.AudioFile(chunk_path) as source:
                audio_data = recognizer.record(source)

            try:
                text = recognizer.recognize_google(audio_data)
                full_text += f"\n[Chunk {i+1}]\n{text}\n"
            except sr.UnknownValueError:
                full_text += f"\n[Chunk {i+1}] (Unrecognized audio)\n"
            except Exception as e:
                full_text += f"\n[Chunk {i+1}] Error: {e}\n"

            # remove chunk after processing
            os.remove(chunk_path)

        #  Save transcript
        with open(text_file, "w", encoding="utf-8") as f:
            f.write(full_text.strip())

        print(f" Transcription saved: {text_file}\n")

        os.remove(wav_path)

    except Exception as e:
        print(f" Error with {file}: {type(e).__name__} → {e}\n")

print("\n All done! Transcripts are saved in the 'transcripts' folder.\n")
