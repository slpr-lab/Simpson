"""Simpson: a speaker embedder that measures similarity like a person."""

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn
from transformers import WavLMConfig, WavLMModel

SAMPLE_RATE = 16000


def load_audio(audio: str | Path | np.ndarray | torch.Tensor, sr: int | None = None) -> torch.Tensor:
    """Return a mono 16 kHz waveform from a file, or from a mono waveform and its sample rate."""
    if isinstance(audio, (str, Path)):
        samples, sr = sf.read(audio, dtype="float32", always_2d=True)
        wav = torch.from_numpy(samples).mean(dim=1)
    else:
        wav = torch.as_tensor(audio, dtype=torch.float32)
        if wav.ndim != 1 or sr is None:
            raise ValueError("Give a waveform as a 1-D mono array together with its sample rate `sr`.")
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    if wav.numel() < SAMPLE_RATE // 10:
        raise ValueError("Audio is shorter than 0.1 s.")
    return wav


def conv_block(in_dim: int, out_dim: int, kernel: int = 1, dilation: int = 1) -> nn.Sequential:
    padding = dilation * (kernel - 1) // 2
    return nn.Sequential(
        nn.Conv1d(in_dim, out_dim, kernel, padding=padding, dilation=dilation),
        nn.ReLU(),
        nn.BatchNorm1d(out_dim),
    )


class SERes2Block(nn.Module):
    """SE-Res2 block of ECAPA-TDNN."""

    def __init__(self, dim: int, dilation: int, scale: int = 8, bottleneck: int = 128) -> None:
        super().__init__()
        self.scale = scale
        self.conv_in = conv_block(dim, dim)
        self.res2 = nn.ModuleList(conv_block(dim // scale, dim // scale, 3, dilation) for _ in range(scale - 1))
        self.conv_out = conv_block(dim, dim)
        self.se = nn.Sequential(nn.Linear(dim, bottleneck), nn.ReLU(), nn.Linear(bottleneck, dim), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        groups = self.conv_in(x).chunk(self.scale, dim=1)
        y, outputs = 0, []
        for conv, group in zip(self.res2, groups):
            y = conv(y + group)
            outputs.append(y)
        h = self.conv_out(torch.cat([*outputs, groups[-1]], dim=1))
        return x + h * self.se(h.mean(dim=2)).unsqueeze(2)


class AttentiveStatsPool(nn.Module):
    """Attention-weighted mean and standard deviation over time."""

    def __init__(self, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.attention = nn.Sequential(nn.Conv1d(dim, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.attention(x).softmax(dim=2)
        mean = (weight * x).sum(dim=2)
        var = (weight * x**2).sum(dim=2) - mean**2
        return torch.cat([mean, var.clamp(min=1e-9).sqrt()], dim=1)


class Simpson(nn.Module):
    """WavLM-Large (lowest 3 layers) with an ECAPA head and a per-layer statistics path."""

    def __init__(self, score_scale: float) -> None:
        super().__init__()
        self.score_scale = score_scale

        # backbone
        config = WavLMConfig(
            hidden_size=1024,
            num_hidden_layers=3,
            num_attention_heads=16,
            intermediate_size=4096,
            feat_extract_norm="layer",
            do_stable_layer_norm=True,
            apply_spec_augment=False,
            mask_time_prob=0.0,
        )
        self.backbone = WavLMModel(config)
        # weight normalization is already merged in the released weights
        self.backbone.encoder.pos_conv_embed.conv = nn.Conv1d(1024, 1024, 128, padding=64, groups=16)

        # ECAPA head
        self.conv_in = conv_block(1024, 512, 5)
        self.blocks = nn.ModuleList(SERes2Block(512, dilation) for dilation in (2, 3, 4))
        self.conv_out = nn.Conv1d(3 * 512, 1536, 1)
        self.pool = AttentiveStatsPool(1536)
        self.norm = nn.BatchNorm1d(2 * 1536)
        self.proj = nn.Linear(2 * 1536, 256)

        # mean and standard deviation of layers 0-3
        self.stats_proj = nn.ModuleList(nn.Linear(2 * 1024, 256) for _ in range(4))

    @classmethod
    def from_pretrained(cls, repo_or_dir: str = "slpr-lab/Simpson") -> "Simpson":
        """Load the model from the Hugging Face Hub or from a local directory."""

        def fetch(name: str) -> str | Path:
            path = Path(repo_or_dir) / name
            return path if path.is_file() else hf_hub_download(repo_or_dir, name)

        model = cls(json.loads(Path(fetch("config.json")).read_text())["score_scale"])
        model.load_state_dict(load_file(fetch("model.safetensors")))
        return model.eval()

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """(batch, samples) at 16 kHz -> (batch, 256) unit vectors."""
        wav = F.layer_norm(wav, wav.shape[-1:])
        output = self.backbone(wav, output_hidden_states=True)
        # hidden_states[-1] is taken before the final LayerNorm in transformers 5 and after it in transformers 4
        layers = [*output.hidden_states[:-1], output.last_hidden_state]

        x = self.conv_in(F.instance_norm(layers[-1].transpose(1, 2)))
        outputs = []
        for block in self.blocks:
            x = block(x)
            outputs.append(x)
        x = self.proj(self.norm(self.pool(F.relu(self.conv_out(torch.cat(outputs, dim=1))))))

        for layer, proj in zip(layers, self.stats_proj):
            x = x + proj(torch.cat([layer.mean(dim=1), layer.std(dim=1)], dim=1))
        return F.normalize(x, dim=-1)

    @torch.inference_mode()
    def embed(self, audio: str | Path | np.ndarray | torch.Tensor, sr: int | None = None) -> torch.Tensor:
        """Return the 256-dimensional embedding of one utterance."""
        wav = load_audio(audio, sr).to(self.proj.weight.device)
        return self(wav.unsqueeze(0)).squeeze(0)

    def cosine(self, reference, audio, sr: int | None = None) -> float:
        """Return the cosine similarity of two utterances."""
        return float(self.embed(reference, sr) @ self.embed(audio, sr))

    def score(self, reference, audio, sr: int | None = None) -> float:
        """Return the similarity of two utterances, from 0 to 1. Higher is more similar."""
        # cosine rescaled on the VoxSim training set
        return math.exp((self.cosine(reference, audio, sr) - 1) / self.score_scale)
