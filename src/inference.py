"""Inference: caption generation via greedy decoding or beam search.

Exposes ``generate_caption(image_path, model) -> str`` as required by the assignment.
The model is expected to be a :class:`CaptioningModel`; the vocabulary is taken from the
model (if attached as ``model.vocab``), an explicit argument, or loaded from the config
path.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from PIL import Image

from .config import Config, config
from .data.dataset import get_transform
from .data.vocabulary import Vocabulary


def _resolve_vocab(model, vocab: Optional[Vocabulary], cfg: Config) -> Vocabulary:
    if vocab is not None:
        return vocab
    if getattr(model, "vocab", None) is not None:
        return model.vocab
    return Vocabulary.load(cfg.vocab_path)


def load_image(image_path: str, cfg: Config = config) -> torch.Tensor:
    """Load an image and apply the evaluation transform -> (1, 3, H, W)."""
    transform = get_transform(cfg, train=False)
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


@torch.no_grad()
def greedy_decode(
    model, image: torch.Tensor, vocab: Vocabulary, max_len: int, device: str
) -> Tuple[List[str], List]:
    """Greedy decoding. Returns (words, alphas)."""
    model.eval()
    encoder_out = model.encoder(image.to(device))   # (1, num_pixels, encoder_dim)
    decoder = model.decoder

    h, c = decoder.init_hidden_state(encoder_out)
    prev = torch.tensor([vocab.start_idx], dtype=torch.long, device=device)

    words: List[str] = []
    alphas: List = []
    for _ in range(max_len):
        emb = decoder.embedding(prev)                # (1, embed_dim)
        logits, alpha, h, c = decoder.step(emb, encoder_out, h, c)
        nxt = int(logits.argmax(dim=1).item())
        alphas.append(alpha.squeeze(0).cpu().tolist())
        if nxt == vocab.end_idx:
            break
        words.append(vocab.idx2word.get(nxt, vocab.unk_token))
        prev = torch.tensor([nxt], dtype=torch.long, device=device)

    return words, alphas


@torch.no_grad()
def beam_search_decode(
    model, image: torch.Tensor, vocab: Vocabulary, beam_size: int, max_len: int,
    device: str,
) -> Tuple[List[str], List]:
    """Beam search decoding. Returns (words, alphas) for the best completed sequence."""
    model.eval()
    k = beam_size
    encoder_out = model.encoder(image.to(device))     # (1, num_pixels, encoder_dim)
    num_pixels = encoder_out.size(1)
    encoder_dim = encoder_out.size(2)
    decoder = model.decoder

    # Expand to k copies.
    encoder_out = encoder_out.expand(k, num_pixels, encoder_dim)

    seqs = torch.full((k, 1), vocab.start_idx, dtype=torch.long, device=device)
    top_scores = torch.zeros(k, 1, device=device)
    seqs_alpha = [[[]] for _ in range(k)]  # per-beam list of alpha vectors

    h, c = decoder.init_hidden_state(encoder_out)

    complete_seqs: List[List[int]] = []
    complete_scores: List[float] = []
    complete_alphas: List[List] = []

    step = 1
    while True:
        prev = seqs[:, -1]                              # (k,)
        emb = decoder.embedding(prev)                   # (k, embed_dim)
        logits, alpha, h, c = decoder.step(emb, encoder_out, h, c)
        log_probs = torch.log_softmax(logits, dim=1)    # (k, vocab)
        scores = top_scores.expand_as(log_probs) + log_probs

        if step == 1:
            # All beams identical at the first step.
            top_scores, top_words = scores[0].topk(k, dim=0)
        else:
            top_scores, top_words = scores.view(-1).topk(k, dim=0)

        prev_beam = torch.div(top_words, len(vocab), rounding_mode="floor")
        next_word = top_words % len(vocab)

        seqs = torch.cat([seqs[prev_beam], next_word.unsqueeze(1)], dim=1)
        new_alpha = [seqs_alpha[int(b)] + [alpha[int(b)].cpu().tolist()] for b in prev_beam]
        seqs_alpha = new_alpha
        top_scores = top_scores.unsqueeze(1)

        incomplete = [i for i, w in enumerate(next_word.tolist()) if w != vocab.end_idx]
        complete = [i for i in range(len(next_word)) if i not in incomplete]

        for i in complete:
            complete_seqs.append(seqs[i].tolist())
            complete_scores.append(float(top_scores[i].item()))
            complete_alphas.append(seqs_alpha[i])

        k -= len(complete)
        if k <= 0:
            break

        seqs = seqs[incomplete]
        seqs_alpha = [seqs_alpha[i] for i in incomplete]
        h = h[prev_beam[incomplete]]
        c = c[prev_beam[incomplete]]
        encoder_out = encoder_out[incomplete]
        top_scores = top_scores[incomplete]

        step += 1
        if step > max_len:
            # Force-complete the remaining beams.
            for i in range(len(seqs)):
                complete_seqs.append(seqs[i].tolist())
                complete_scores.append(float(top_scores[i].item()))
                complete_alphas.append(seqs_alpha[i])
            break

    if not complete_seqs:
        return [], []

    # Length-normalize to avoid favoring short captions.
    best = max(
        range(len(complete_seqs)),
        key=lambda i: complete_scores[i] / max(len(complete_seqs[i]), 1),
    )
    seq = complete_seqs[best]
    alphas = complete_alphas[best]

    specials = {vocab.start_idx, vocab.end_idx, vocab.pad_idx}
    words: List[str] = []
    kept_alphas: List = []
    # alphas[j] corresponds to the token produced at position j (skip the <start>).
    for pos, idx in enumerate(seq):
        if idx in specials:
            continue
        words.append(vocab.idx2word.get(int(idx), vocab.unk_token))
        a_pos = pos  # seqs_alpha gained one entry per generated step starting at index 1
        if a_pos < len(alphas):
            kept_alphas.append(alphas[a_pos])

    return words, kept_alphas


def generate_caption(
    image_path: str,
    model,
    vocab: Optional[Vocabulary] = None,
    beam_size: Optional[int] = None,
    cfg: Config = config,
    device: Optional[str] = None,
    return_attention: bool = False,
):
    """Take a path to an image and return a generated caption string.

    Satisfies the required signature ``generate_caption(image_path, model) -> str``.
    When ``return_attention`` is True, returns ``(caption, words, alphas)`` for
    visualization.
    """
    device = device or cfg.resolve_device()
    vocab = _resolve_vocab(model, vocab, cfg)
    model = model.to(device)
    model.eval()

    image = load_image(image_path, cfg)
    max_len = cfg.max_caption_length
    beam_size = cfg.beam_size if beam_size is None else beam_size

    if beam_size and beam_size > 1:
        words, alphas = beam_search_decode(model, image, vocab, beam_size, max_len, device)
    else:
        words, alphas = greedy_decode(model, image, vocab, max_len, device)

    caption = " ".join(words)
    if return_attention:
        return caption, words, alphas
    return caption
