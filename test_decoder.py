import torch
from ruamel.yaml import YAML
from models.new_bart_token_enc import BartCaptionModel

with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

model = BartCaptionModel(config)
model.eval()

print("Vocabulary size:", model.vocab_size)

captions = [
    "A dog is barking.",
    "People are talking while a car passes by."
]

for batch_size in [1, 2]:

    embeddings = torch.randn(batch_size, 94, 768)
    text = captions[:batch_size]

    with torch.no_grad():
        loss = model.forward_decoder(text, embeddings)

    print("Batch size:", batch_size)
    print("Input shape:", embeddings.shape)
    print("Captions:", text)
    print("Loss:", loss.item())
    print("Loss is finite:", torch.isfinite(loss).item())

    assert loss.ndim == 0
    assert torch.isfinite(loss)