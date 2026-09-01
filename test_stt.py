from src.audio.stt import record_audio, transcribe
import os

print("Recording... speak now")
wav = record_audio(duration=5, sample_rate=16000)
print("Recorded to:", wav, "| exists:", os.path.exists(wav), "| size:", os.path.getsize(wav), "bytes")

print("Transcribing...")
text = transcribe(wav, model_path="/home/pravir/whisper.cpp/models/ggml-base.en.bin")
print("Transcript:", repr(text))