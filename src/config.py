"""Central configuration for the image captioning project.

All paths, model dimensions, and hyperparameters live here so that the data pipeline,
training, and inference stay in sync. Values are intentionally conservative to fit a
6 GB GPU; override them as needed for a full training run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    project_root: str = PROJECT_ROOT
    data_dir: str = os.path.join(PROJECT_ROOT, "caption_data")
    images_dir: str = os.path.join(PROJECT_ROOT, "caption_data", "Images")
    captions_file: str = os.path.join(PROJECT_ROOT, "caption_data", "captions.txt")
    output_dir: str = os.path.join(PROJECT_ROOT, "outputs")
    checkpoint_dir: str = os.path.join(PROJECT_ROOT, "outputs", "checkpoints")
    vocab_path: str = os.path.join(PROJECT_ROOT, "outputs", "vocab.pkl")
    splits_path: str = os.path.join(PROJECT_ROOT, "outputs", "splits.json")
    log_path: str = os.path.join(PROJECT_ROOT, "outputs", "train_log.json")

    val_fraction: float = 0.1
    test_fraction: float = 0.1
    seed: int = 42

    min_word_freq: int = 5
    max_caption_length: int = 50

    pad_token: str = "<pad>"
    start_token: str = "<start>"
    end_token: str = "<end>"
    unk_token: str = "<unk>"

    image_size: int = 224
    resize_size: int = 256
    norm_mean: tuple = (0.485, 0.456, 0.406)
    norm_std: tuple = (0.229, 0.224, 0.225)

    encoder_backbone: str = "resnet50"
    encoded_image_size: int = 14
    encoder_dim: int = 2048
    embed_dim: int = 256
    attention_dim: int = 512
    decoder_dim: int = 512
    dropout: float = 0.5
    fine_tune_encoder: bool = False

    batch_size: int = 32
    num_workers: int = 0
    epochs: int = 20
    encoder_lr: float = 1e-4
    decoder_lr: float = 4e-4
    grad_clip: float = 5.0
    alpha_c: float = 1.0
    early_stopping_patience: int = 5
    use_amp: bool = True

    beam_size: int = 3

    device: Optional[str] = None

    def resolve_device(self) -> str:
        """Return the device string, defaulting to CUDA when available."""
        if self.device is not None:
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def ensure_dirs(self) -> None:
        """Create output directories if they do not exist."""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def to_dict(self) -> dict:
        return asdict(self)


config = Config()
