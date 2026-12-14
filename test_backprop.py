import torch
from ruamel.yaml import YAML
from models.new_bart_token_enc import BartCaptionModel

with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

torch.manual_seed(42)

model = BartCaptionModel(config)
model.train()
model.mix_audio = False

optimizer = torch.optim.SGD(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)

audios = torch.randn(1, 320000)
captions = ["A dog is barking."]

optimizer.zero_grad()

loss = model(
    audios,
    specs=None,
    captions=captions
)

print("Loss:", loss.item())

assert torch.isfinite(loss)

loss.backward()

for name, component in [
    ("Audio encoder", model.encoder),
    ("Semantic encoder", model.token_encoder),
    ("Projection layer", model.token_proj),
    ("BART decoder", model.decoder)
]:
    gradients = [
        p.grad for p in component.parameters()
        if p.grad is not None
    ]

    print(name)
    print("Parameters receiving gradients:", len(gradients))
    print("All gradients finite:",
          all(torch.isfinite(g).all().item() for g in gradients))

    if name == "Audio encoder":
        assert len(gradients) == 0
    else:
        assert len(gradients) > 0
        assert all(torch.isfinite(g).all().item() for g in gradients)

before = model.token_encoder.query_tokens.detach().clone()

optimizer.step()

after = model.token_encoder.query_tokens.detach()

change = (after - before).abs().sum().item()

print("Query token parameter change:", change)
print("Query tokens updated:", change > 0)

assert change > 0