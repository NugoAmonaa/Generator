"""Bahdanau (additive) soft attention over encoder annotation vectors."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    """Additive attention.

    Given encoder annotations ``a`` (B, num_pixels, encoder_dim) and the decoder hidden
    state ``h`` (B, decoder_dim), compute attention weights over the spatial locations
    and the resulting context vector.
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(
        self, encoder_out: torch.Tensor, decoder_hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(context, alpha)``.

        context: ``(B, encoder_dim)`` attended image features.
        alpha:   ``(B, num_pixels)`` attention weights (sum to 1 per sample).
        """
        att1 = self.encoder_att(encoder_out)            # (B, num_pixels, attn_dim)
        att2 = self.decoder_att(decoder_hidden)         # (B, attn_dim)
        att = self.full_att(self.relu(att1 + att2.unsqueeze(1)))  # (B, num_pixels, 1)
        att = att.squeeze(2)                            # (B, num_pixels)
        alpha = self.softmax(att)                       # (B, num_pixels)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (B, encoder_dim)
        return context, alpha
