import torch
from ruamel.yaml import YAML
from models.token_encoder import TokenEncoder, Projection

with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

token_encoder = TokenEncoder(config)
projection = Projection(1536, 768)

token_encoder.eval()
projection.eval()

for batch_size in [1, 2]:
    audio_embs = torch.randn(batch_size, 94, 768)

    with torch.no_grad():
        semantic_embs, _ = token_encoder(
            audio_embs,
            training=False
        )

        combined = torch.cat(
            (semantic_embs, audio_embs),
            dim=2
        )

        final_output, _ = projection(
            combined,
            specs=None,
            mix_up=False
        )

    print("Batch size:", batch_size)
    print("Audio embeddings:", audio_embs.shape)
    print("Semantic embeddings:", semantic_embs.shape)
    print("Combined embeddings:", combined.shape)
    print("Projected embeddings:", final_output.shape)
    print("All values finite:", torch.isfinite(final_output).all().item())

    assert final_output.shape == (batch_size, 94, 768)
    assert torch.isfinite(final_output).all()