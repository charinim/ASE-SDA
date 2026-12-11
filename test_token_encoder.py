import torch
from ruamel.yaml import YAML
from models.token_encoder import TokenEncoder

with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

model = TokenEncoder(config)
model.eval()

for batch_size in [1, 2]:
    embeddings = torch.randn(batch_size, 94, 768)

    with torch.no_grad():
        output, mixdict = model(embeddings, training=False)

    print("Batch size:", batch_size)
    print("Input shape:", embeddings.shape)
    print("Output shape:", output.shape)
    print("All values finite:", torch.isfinite(output).all().item())
    print("Mixup:", mixdict)

    assert output.shape == (batch_size, 94, 768)