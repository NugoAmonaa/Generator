"""Utilities: seeding, checkpoint save/load, metric accumulators, and visualization."""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import Config, config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AverageMeter:
    """Tracks the running average of a scalar value."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def save_checkpoint(
    path: str,
    epoch: int,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    best_bleu4: float,
    epochs_since_improvement: int,
    cfg: Config = config,
) -> None:
    """Save a training checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "epoch": epoch,
        "best_bleu4": best_bleu4,
        "epochs_since_improvement": epochs_since_improvement,
        "encoder_state_dict": model.encoder.state_dict(),
        "decoder_state_dict": model.decoder.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "vocab_size": model.vocab_size,
        "config": cfg.to_dict(),
    }
    torch.save(state, path)


def load_checkpoint(
    path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Optional[str] = None,
) -> Dict:
    """Load a checkpoint into the model (and optimizer if provided)."""
    # weights_only=False because checkpoints also store a config dict (not just tensors).
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.encoder.load_state_dict(state["encoder_state_dict"])
    model.decoder.load_state_dict(state["decoder_state_dict"])
    if optimizer is not None and state.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    return state


def append_log(log_path: str, entry: Dict) -> None:
    """Append a JSON line entry to the training log file."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    history: List[Dict] = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append(entry)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def visualize_attention(
    image_path: str,
    words: List[str],
    alphas,
    encoded_image_size: int = 14,
    smooth: bool = True,
    save_path: Optional[str] = None,
):
    """Plot the attention map over the image for each generated word.

    ``alphas`` is a list/array of length ``len(words)`` where each element is a
    ``num_pixels`` attention vector (num_pixels = encoded_image_size**2).
    Returns the matplotlib figure.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image

    try:
        from skimage.transform import resize as sk_resize  # optional
    except Exception:
        sk_resize = None

    image = Image.open(image_path).convert("RGB").resize((224, 224))
    alphas = np.array([np.array(a).reshape(encoded_image_size, encoded_image_size)
                       for a in alphas])

    n = len(words)
    cols = 5
    rows = int(np.ceil((n + 1) / cols))
    fig = plt.figure(figsize=(cols * 3, rows * 3))

    ax = fig.add_subplot(rows, cols, 1)
    ax.imshow(image)
    ax.set_title("input")
    ax.axis("off")

    for t, word in enumerate(words):
        ax = fig.add_subplot(rows, cols, t + 2)
        ax.imshow(image)
        alpha = alphas[t]
        if sk_resize is not None:
            upscaled = sk_resize(alpha, (224, 224), order=3, mode="reflect")
        else:
            upscaled = np.array(
                Image.fromarray((alpha / alpha.max() * 255).astype(np.uint8)).resize((224, 224))
            ) / 255.0
        ax.imshow(upscaled, alpha=0.6, cmap="jet")
        ax.set_title(word, fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig
