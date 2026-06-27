"""LSTM decoder with Bahdanau attention (Show, Attend and Tell)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from ..config import Config, config
from .attention import BahdanauAttention


class DecoderWithAttention(nn.Module):
    def __init__(self, vocab_size: int, cfg: Config = config) -> None:
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.encoder_dim = cfg.encoder_dim
        self.embed_dim = cfg.embed_dim
        self.decoder_dim = cfg.decoder_dim

        self.attention = BahdanauAttention(
            cfg.encoder_dim, cfg.decoder_dim, cfg.attention_dim
        )
        self.embedding = nn.Embedding(vocab_size, cfg.embed_dim)
        self.dropout = nn.Dropout(p=cfg.dropout)
        self.decode_step = nn.LSTMCell(
            cfg.embed_dim + cfg.encoder_dim, cfg.decoder_dim, bias=True
        )
        self.init_h = nn.Linear(cfg.encoder_dim, cfg.decoder_dim)
        self.init_c = nn.Linear(cfg.encoder_dim, cfg.decoder_dim)
        # Gating scalar on the context vector (the "beta" gate from the paper).
        self.f_beta = nn.Linear(cfg.decoder_dim, cfg.encoder_dim)
        self.sigmoid = nn.Sigmoid()
        self.fc = nn.Linear(cfg.decoder_dim, vocab_size)

        self._init_weights()

    def _init_weights(self) -> None:
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)

    def init_hidden_state(self, encoder_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = encoder_out.mean(dim=1)  # (B, encoder_dim)
        h = self.init_h(mean)
        c = self.init_c(mean)
        return h, c

    def step(
        self,
        embeddings: torch.Tensor,
        encoder_out: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a single decoding step. Used by both training and inference.

        Returns ``(logits, alpha, h, c)``.
        """
        context, alpha = self.attention(encoder_out, h)
        gate = self.sigmoid(self.f_beta(h))         # (B, encoder_dim)
        context = gate * context
        lstm_input = torch.cat([embeddings, context], dim=1)
        h, c = self.decode_step(lstm_input, (h, c))
        logits = self.fc(self.dropout(h))           # (B, vocab_size)
        return logits, alpha, h, c

    def forward(
        self,
        encoder_out: torch.Tensor,
        encoded_captions: torch.Tensor,
        caption_lengths: torch.Tensor,
    ):
        """Teacher-forced forward pass over a (length-sorted) batch.

        Parameters
        ----------
        encoder_out: ``(B, num_pixels, encoder_dim)``.
        encoded_captions: ``(B, T)`` padded caption token ids (includes <start>/<end>).
        caption_lengths: ``(B,)`` true lengths (including <start>/<end>).

        Returns
        -------
        predictions: ``(B, max_decode_len, vocab_size)``
        encoded_captions, decode_lengths, alphas, sort_ind
        """
        batch_size = encoder_out.size(0)

        # Sort by decreasing length (the collate_fn already does this, but be safe).
        caption_lengths, sort_ind = caption_lengths.sort(dim=0, descending=True)
        encoder_out = encoder_out[sort_ind]
        encoded_captions = encoded_captions[sort_ind]

        embeddings = self.embedding(encoded_captions)  # (B, T, embed_dim)
        h, c = self.init_hidden_state(encoder_out)

        # We do not decode at the <end> position, so subtract 1.
        decode_lengths = (caption_lengths - 1).tolist()
        max_len = max(decode_lengths)
        num_pixels = encoder_out.size(1)

        predictions = encoder_out.new_zeros(batch_size, max_len, self.vocab_size)
        alphas = encoder_out.new_zeros(batch_size, max_len, num_pixels)

        for t in range(max_len):
            # Only process samples whose caption is still being generated at step t.
            batch_t = sum(l > t for l in decode_lengths)
            logits, alpha, h_t, c_t = self.step(
                embeddings[:batch_t, t, :],
                encoder_out[:batch_t],
                h[:batch_t],
                c[:batch_t],
            )
            predictions[:batch_t, t, :] = logits
            alphas[:batch_t, t, :] = alpha
            h, c = h_t, c_t

        return predictions, encoded_captions, decode_lengths, alphas, sort_ind
