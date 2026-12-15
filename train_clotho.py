import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from ruamel.yaml import YAML
from tqdm import tqdm

from models.new_bart_token_enc import BartCaptionModel
from data_handling.caption_dataset import AudioCaptionDataset
from data_handling.captionmodule import train_collate_fn


# Arguments
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--device", default="cpu")
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()


# Configuration
with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

torch.manual_seed(config["seed"])
random.seed(config["seed"])
np.random.seed(config["seed"])

device = torch.device(args.device)


# Datasets
train_dataset = AudioCaptionDataset(
    config["audio_args"],
    dataset="Clotho",
    split="train"
)

val_dataset = AudioCaptionDataset(
    config["audio_args"],
    dataset="Clotho",
    split="val"
)


# Small test run
if args.smoke:
    train_dataset = Subset(train_dataset, [0, 5, 10, 15])
    val_dataset = Subset(val_dataset, [0, 5])
    args.epochs = 1

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


# Data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=0,
    drop_last=True,
    collate_fn=train_collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=0,
    collate_fn=train_collate_fn
)


# Initialize model
model = BartCaptionModel(config).to(device)


# Optimizer
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=config["optim_args"]["lr"],
    betas=tuple(config["optim_args"]["betas"]),
    eps=config["optim_args"]["eps"],
    weight_decay=config["optim_args"]["weight_decay"]
)


# Validation without mixup
@torch.no_grad()
def validate():

    model.eval()

    total_loss = 0
    count = 0

    for audios, specs, captions, names in val_loader:

        if audios is None:
            raise RuntimeError("Validation audio loading failed.")

        audios = audios.float().to(device)

        audio_embs = model.forward_encoder(audios)

        token_embs, _ = model.forward_token_encoder(
            audio_embs,
            training=False
        )

        fused = torch.cat(
            (token_embs, audio_embs),
            dim=-1
        )

        fused, _ = model.token_proj(
            fused,
            specs=None,
            mix_up=False
        )

        loss = model.forward_decoder(captions, fused)

        total_loss += loss.item()
        count += 1

    return total_loss / count


# Checkpoint location
Path("outputs").mkdir(exist_ok=True)

checkpoint_path = (
    "outputs/clotho_smoke.pt"
    if args.smoke
    else "outputs/best_clotho_model.pt"
)

best_val_loss = float("inf")


# Training loop
for epoch in range(args.epochs):

    model.train()
    train_loss = 0
    count = 0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{args.epochs}"
    )

    for audios, specs, captions, names in progress:

        if audios is None or len(captions) < 2:
            raise RuntimeError("Training batch loading failed.")

        audios = audios.float().to(device)

        if specs is not None:
            specs = specs.float().to(device)

        optimizer.zero_grad()

        loss = model(audios, specs, captions)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            config["training"]["clip_grad"]
        )

        optimizer.step()

        train_loss += loss.item()
        count += 1

        progress.set_postfix(loss=f"{loss.item():.4f}")

    train_loss /= count
    val_loss = validate()

    print(f"\nEpoch {epoch + 1}")
    print(f"Training loss: {train_loss:.4f}")
    print(f"Validation loss: {val_loss:.4f}")

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss
            },
            checkpoint_path
        )

        print("Best model saved:", checkpoint_path)

print("\nTraining complete.")