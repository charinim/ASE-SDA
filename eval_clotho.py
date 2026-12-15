import argparse
import json

import torch
from tqdm import tqdm
from ruamel.yaml import YAML
from transformers.modeling_outputs import BaseModelOutput

from models.new_bart_token_enc import BartCaptionModel
from data_handling.caption_dataset import AudioCaptionDataset


# Arguments
parser = argparse.ArgumentParser()
parser.add_argument(
    "--checkpoint",
    default="outputs/best_clotho_model.pt"
)
parser.add_argument("--device", default="cpu")
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()


# Load configuration
with open("settings/settings.yaml", "r") as f:
    config = YAML(typ="safe").load(f)

device = torch.device(args.device)


# Initialize model
model = BartCaptionModel(config)


# Load trained weights
checkpoint = torch.load(
    args.checkpoint,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model"], strict=True)

model = model.to(device)
model.eval()

print("Loaded checkpoint:", args.checkpoint)
print("Trained epoch:", checkpoint.get("epoch"))
print("Validation loss:", checkpoint.get("val_loss"))


# Load evaluation dataset
dataset = AudioCaptionDataset(
    config["audio_args"],
    dataset="Clotho",
    split="test"
)

num_samples = len(dataset)

if args.limit is not None:
    num_samples = min(args.limit, len(dataset))

print("Dataset size:", len(dataset))
print("Evaluating:", num_samples)
print("Device:", device)


# Caption generation
@torch.inference_mode()
def generate_caption(audio):

    # Audio encoder
    audio_embs = model.forward_encoder(audio)

    # Semantic token encoder
    token_embs, _ = model.forward_token_encoder(
        audio_embs,
        training=False
    )

    # Feature fusion
    fused = torch.cat(
        (token_embs, audio_embs),
        dim=-1
    )

    fused, _ = model.token_proj(
        fused,
        specs=None,
        mix_up=False
    )

    # Generate caption using beam search
    outputs = model.decoder.generate(
        encoder_outputs=BaseModelOutput(
            last_hidden_state=fused
        ),
        num_beams=3,
        max_length=30,
        min_length=2,
        do_sample=False
    )

    return model.tokenizer.decode_batch(
        outputs.cpu().tolist()
    )[0]


# Output filename
output_file = (
    "predictions_preview.jsonl"
    if args.limit is not None
    else "predictions.jsonl"
)


# Evaluation loop
with open(output_file, "w") as f:

    for i in tqdm(range(num_samples)):

        waveform, references, name, length = dataset[i]

        if waveform is None:
            raise RuntimeError(
                f"Failed to load {dataset.wav_paths[i]}"
            )

        audio = torch.tensor(
            waveform,
            dtype=torch.float32
        ).unsqueeze(0).to(device)

        prediction = generate_caption(audio)

        print("\nAudio:", name)
        print("Prediction:", prediction)
        print("Reference captions:")

        for reference in references:
            print("-", reference)

        result = {
            "file_name": name,
            "prediction": prediction,
            "references": references
        }

        f.write(json.dumps(result) + "\n")
        f.flush()


print("\nEvaluation complete.")
print("Predictions saved to:", output_file)