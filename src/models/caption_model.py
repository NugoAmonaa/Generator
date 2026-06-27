"""Full captioning model: encoder + attention decoder, plus a save/load helper."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from ..config import Config, config
from .decoder import DecoderWithAttention
from .encoder import Encoder


class CaptioningModel(nn.Module):
    """Wraps the :class:`Encoder` and :class:`DecoderWithAttention`."""

    def __init__(self, vocab_size: int, cfg: Config = config) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.encoder = Encoder(cfg)
        self.decoder = DecoderWithAttention(vocab_size, cfg)

    def forward(
        self,
        images: torch.Tensor,
        encoded_captions: torch.Tensor,
        caption_lengths: torch.Tensor,
    ):
        encoder_out = self.encoder(images)
        return self.decoder(encoder_out, encoded_captions, caption_lengths)

    # ------------------------------------------------------------- trainable
    def trainable_parameters(self):
        return (p for p in self.parameters() if p.requires_grad)


def build_model(vocab_size: int, cfg: Config = config) -> CaptioningModel:
    model = CaptioningModel(vocab_size, cfg)
    return model
