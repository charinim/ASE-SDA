import torch
from transformers.modeling_outputs import BaseModelOutput

from transformers import PreTrainedModel
from models.audio_encoder_config import AudioEncoderConfig

# convnext
from audioset_convnext_inf.pytorch.convnext import convnext_tiny

class AudioEncoderModel(PreTrainedModel):
    config_class = AudioEncoderConfig

    def __init__(self, config):
        super(AudioEncoderModel, self).__init__(config)
        self.config = config

        model_path = 'convnext_tiny_465mAP_BL_AC_70kit.pth'
        # self.audio_enc =  ConvNeXt.from_pretrained(pretrained_checkpoint_path=model_path)
        self.audio_enc =  convnext_tiny(
                            pretrained=False,
                            strict=False,
                            drop_path_rate=0.0,
                            after_stem_dim=[252, 56],
                            use_speed_perturb=False,
                        )
        checkpoint = torch.load(
                model_path,
                map_location="cpu",
                weights_only=False
        )
        self.audio_enc.load_state_dict(checkpoint['model'])


        if config.freeze:
            for name, param in self.audio_enc.named_parameters():
                if "fc1" not in name:
                    param.requires_grad = False

    def forward(self, input_ids,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True
                ):
        features = self.audio_enc.forward_frame_embeddings(input_ids)
        features = features.permute(0, 3, 2, 1)
        audio_embeds = {"frame_embeddings": features}

        if not return_dict:
            return (audio_embeds, )

        return BaseModelOutput(audio_embeds, None, None)
    


