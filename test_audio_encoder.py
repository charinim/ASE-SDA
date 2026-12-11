import torch
from ruamel.yaml import YAML
from models.audio_encoder import AudioEncoderModel
from models.audio_encoder_config import AudioEncoderConfig
import torch.nn.functional as F

with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

encoder_config = AudioEncoderConfig(
    **config["audio_encoder_args"],
    audio_args=config["audio_args"]
)

model = AudioEncoderModel(encoder_config)
model.eval()

audio = torch.randn(1, 320000)

for batch_size in [1, 2]:
    audio = torch.randn(batch_size, 320000)

    with torch.no_grad():
        output = model(audio)

        features = output.last_hidden_state["frame_embeddings"]

        encoder_outputs = torch.mean(features, dim=1)

        if encoder_outputs.shape[1] != 94:
            encoder_outputs = F.interpolate(
                encoder_outputs.permute(0, 2, 1),
                size=94,
                mode="linear"
            ).permute(0, 2, 1)

    print("Batch size:", batch_size)
    print("Input shape:", audio.shape)
    print("Frame embeddings:", features.shape)
    print("Final encoder output:", encoder_outputs.shape)
    print("All values finite:", torch.isfinite(encoder_outputs).all().item())

    assert encoder_outputs.shape == (batch_size, 94, 768)
    assert torch.isfinite(encoder_outputs).all()