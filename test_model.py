import torch
from ruamel.yaml import YAML
from models.new_bart_token_enc import BartCaptionModel

with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

model = BartCaptionModel(config)
model.eval()
model.mix_audio = False

captions = [
    "A dog is barking.",
    "People are talking while a car passes by."
]

for batch_size in [1, 2]:

    audios = torch.randn(batch_size, 320000)
    text = captions[:batch_size]

    with torch.no_grad():
        loss = model(
            audios,
            specs=None,
            captions=text
        )

    print("Batch size:", batch_size)
    print("Audio shape:", audios.shape)
    print("Captions:", text)
    print("Loss:", loss.item())
    print("Loss is finite:", torch.isfinite(loss).item())

    assert loss.ndim == 0
    assert torch.isfinite(loss)