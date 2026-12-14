import torchaudio

audio_path = "data/clotho/evaluation/Santa Motor.wav"

audio, sr = torchaudio.load(audio_path)

print("Audio shape:", audio.shape)
print("Sample rate:", sr)