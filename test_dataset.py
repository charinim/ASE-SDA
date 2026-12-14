from ruamel.yaml import YAML
from data_handling.caption_dataset import AudioCaptionDataset

with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

dataset = AudioCaptionDataset(
    config["audio_args"],
    dataset="Clotho",
    split="test"
)

print("Dataset size:", len(dataset))
import os

print("Working directory:", os.getcwd())
print("Expected audio path:", dataset.wav_paths[0])
print("File exists:", os.path.exists(dataset.wav_paths[0]))
audio, captions, name, length = dataset[0]

print("Audio filename:", name)
print("Audio samples:", length)
print("Duration:", length / 32000, "seconds")
print("Number of captions:", len(captions))

for i, caption in enumerate(captions):
    print(f"Caption {i + 1}: {caption}")