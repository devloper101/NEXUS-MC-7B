"""Visual token encoder and adapter for the custom NEXUS decoder."""
from dataclasses import dataclass
import torch
from torch import nn
from .model import NEXUSMC


@dataclass
class VideoConfig:
    image_size: int = 224
    max_frames: int = 8
    visual_width: int = 256
    tokens_per_side: int = 4

    def __post_init__(self):
        if min(self.image_size, self.max_frames, self.visual_width, self.tokens_per_side) < 1:
            raise ValueError("Video configuration values must be positive")


class FrameEncoder(nn.Module):
    """Replaceable frame encoder: [B,T,3,H,W] -> [B,T,K,D]."""
    def __init__(self, config):
        super().__init__()
        d = config.visual_width
        self.config = config
        self.features = nn.Sequential(
            nn.Conv2d(3, d, 7, stride=4, padding=3),
            nn.GroupNorm(1, d), nn.GELU(),
            nn.Conv2d(d, d, 3, stride=2, padding=1),
            nn.GroupNorm(1, d), nn.GELU(),
            nn.AdaptiveAvgPool2d((config.tokens_per_side, config.tokens_per_side)),
        )

    def forward(self, frames):
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("Expected frames shaped [B,T,3,H,W]")
        b, t, c, h, w = frames.shape
        if not 1 <= t <= self.config.max_frames:
            raise ValueError("Frame count outside configured range")
        x = self.features(frames.reshape(b*t, c, h, w))
        return x.flatten(2).transpose(1, 2).reshape(b, t, -1, self.config.visual_width)


class VisualAdapter(nn.Module):
    def __init__(self, config, hidden_size, encoder=None):
        super().__init__()
        self.config = config
        self.encoder = encoder if encoder is not None else FrameEncoder(config)
        self.time_embedding = nn.Parameter(torch.zeros(config.max_frames, config.visual_width))
        nn.init.normal_(self.time_embedding, std=0.02)
        self.projector = nn.Sequential(nn.LayerNorm(config.visual_width),
                                       nn.Linear(config.visual_width, hidden_size))

    def forward(self, frames):
        x = self.encoder(frames)
        if (x.ndim != 4 or x.shape[:2] != frames.shape[:2] or
                x.size(2) != self.config.tokens_per_side ** 2 or
                x.size(3) != self.config.visual_width or x.size(1) > self.config.max_frames):
            raise ValueError("Replacement encoder must return [B,T,tokens_per_side**2,visual_width]")
        x = x + self.time_embedding[:x.size(1)][None, :, None, :]
        return self.projector(x).flatten(1, 2)


class MultimodalNEXUSMC(NEXUSMC):
    """Visual prefix followed by text; text-only calls retain the base interface."""
    def __init__(self, cfg, video_config=None, encoder=None):
        super().__init__(cfg)
        self.video_config = video_config or VideoConfig()
        self.visual = VisualAdapter(self.video_config, cfg.hidden_size, encoder)

    def forward(self, input_ids=None, labels=None, *, frames=None, inputs_embeds=None):
        if frames is None:
            return super().forward(input_ids, labels, inputs_embeds=inputs_embeds)
        if input_ids is None or inputs_embeds is not None:
            raise ValueError("Video requires input_ids and no inputs_embeds")
        visual = self.visual(frames)
        if visual.size(0) != input_ids.size(0):
            raise ValueError("Video and text batch sizes differ")
        x = torch.cat((visual.to(self.embed.weight.dtype), self.embed(input_ids)), dim=1)
        if labels is not None:
            ignored = labels.new_full((labels.size(0), visual.size(1)), -100)
            labels = torch.cat((ignored, labels), dim=1)
        return super().forward(labels=labels, inputs_embeds=x)

    @torch.no_grad()
    def generate_video(self, input_ids, frames, max_new_tokens=128, temperature=0.7,
                       eos_token_id=None):
        self.eval()
        visual = self.visual(frames)
        budget = self.config.max_position_embeddings - visual.size(1)
        if budget < 1 or input_ids.size(1) < 1 or input_ids.size(1) > budget:
            raise ValueError("Video prefix and prompt must fit the context")
        for _ in range(max_new_tokens):
            ids = input_ids[:, -budget:]
            x = torch.cat((visual.to(self.embed.weight.dtype), self.embed(ids)), dim=1)
            logits = super().forward(inputs_embeds=x)["logits"][:, -1, :]
            if temperature <= 0:
                token = logits.argmax(-1, keepdim=True)
            else:
                token = torch.multinomial(torch.softmax(logits / temperature, -1), 1)
            input_ids = torch.cat((input_ids, token), dim=1)
            if eos_token_id is not None and (token == eos_token_id).all():
                break
        return input_ids


def load_base_or_multimodal(model, state):
    """Accept legacy text weights or a complete multimodal state, rejecting other gaps."""
    expected = model.state_dict()
    missing = set(expected) - set(state)
    unexpected = set(state) - set(expected)
    visual_keys = {k for k in expected if k.startswith("visual.")}
    if unexpected or (missing and missing != visual_keys):
        raise ValueError(f"Incompatible checkpoint: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    model.load_state_dict(state, strict=not bool(missing))
