import torch
from audioset_convnext_inf.pytorch.convnext import convnext_tiny

model = convnext_tiny(
    pretrained=False,
    strict=False,
    drop_path_rate=0.0,
    after_stem_dim=[252, 56],
    use_speed_perturb=False
)

checkpoint = torch.load(
    "convnext_tiny_465mAP_BL_AC_70kit.pth",
    map_location="cpu",
    weights_only=False
)

model.load_state_dict(checkpoint["model"])
model.eval()

audio = torch.randn(1, 32000 * 10)

with torch.no_grad():
    features = model.forward_frame_embeddings(audio)
    
print("Input shape:", audio.shape)
print("Output shape:", features.shape)
print("All finite:", torch.isfinite(features).all().item())
