"""Training and validation loops for the captioning model.

Provides reusable functions (``train_one_epoch``, ``validate``, ``evaluate_bleu`` and a
high-level ``run_training``) so both the notebook and a CLI can drive training.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader

from .config import Config, config
from .data.dataset import CaptionDataset, get_transform, make_collate_fn
from .data.preprocess import build_splits
from .data.vocabulary import Vocabulary
from .evaluate import compute_bleu
from .inference import greedy_decode
from .models.caption_model import CaptioningModel
from .utils import (
    AverageMeter,
    append_log,
    save_checkpoint,
    set_seed,
)


def _clip_gradient(optimizer: torch.optim.Optimizer, grad_clip: float) -> None:
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def train_one_epoch(
    model: CaptioningModel,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
    cfg: Config,
    scaler: Optional["torch.cuda.amp.GradScaler"] = None,
    epoch: int = 0,
    log_every: int = 50,
) -> float:
    model.train()
    losses = AverageMeter()
    use_amp = scaler is not None

    for i, (images, captions, lengths) in enumerate(loader):
        images = images.to(device)
        captions = captions.to(device)
        lengths = lengths.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            preds, caps_sorted, decode_lengths, alphas, _ = model(images, captions, lengths)
            targets = caps_sorted[:, 1:]  # everything after <start>

            preds_packed = pack_padded_sequence(
                preds, decode_lengths, batch_first=True
            ).data
            targets_packed = pack_padded_sequence(
                targets, decode_lengths, batch_first=True
            ).data

            loss = criterion(preds_packed, targets_packed)
            # Doubly stochastic attention regularization.
            loss = loss + cfg.alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()

        if use_amp:
            scaler.scale(loss).backward()
            if cfg.grad_clip is not None:
                scaler.unscale_(optimizer)
                _clip_gradient(optimizer, cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip is not None:
                _clip_gradient(optimizer, cfg.grad_clip)
            optimizer.step()

        losses.update(loss.item(), sum(decode_lengths))
        if log_every and i % log_every == 0:
            print(
                f"  epoch {epoch} | batch {i}/{len(loader)} | loss {losses.val:.4f} "
                f"(avg {losses.avg:.4f})"
            )

    return losses.avg


@torch.no_grad()
def validate(
    model: CaptioningModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    cfg: Config,
) -> float:
    model.eval()
    losses = AverageMeter()
    for images, captions, lengths in loader:
        images = images.to(device)
        captions = captions.to(device)
        lengths = lengths.to(device)

        preds, caps_sorted, decode_lengths, alphas, _ = model(images, captions, lengths)
        targets = caps_sorted[:, 1:]
        preds_packed = pack_padded_sequence(preds, decode_lengths, batch_first=True).data
        targets_packed = pack_padded_sequence(targets, decode_lengths, batch_first=True).data
        loss = criterion(preds_packed, targets_packed)
        loss = loss + cfg.alpha_c * ((1.0 - alphas.sum(dim=1)) ** 2).mean()
        losses.update(loss.item(), sum(decode_lengths))

    return losses.avg


@torch.no_grad()
def evaluate_bleu(
    model: CaptioningModel,
    image_ids: List[str],
    image_to_caps: Dict[str, List[List[str]]],
    vocab: Vocabulary,
    device: str,
    cfg: Config,
    max_images: Optional[int] = None,
) -> Dict[str, float]:
    """Generate one caption per image (greedy) and compute corpus BLEU."""
    model.eval()
    transform = get_transform(cfg, train=False)
    from PIL import Image

    references: List[List[List[str]]] = []
    hypotheses: List[List[str]] = []

    ids = image_ids if max_images is None else image_ids[:max_images]
    for img in ids:
        path = os.path.join(cfg.images_dir, img)
        image = transform(Image.open(path).convert("RGB")).unsqueeze(0)
        words, _ = greedy_decode(model, image, vocab, cfg.max_caption_length, device)
        hypotheses.append(words)
        references.append(image_to_caps[img])

    return compute_bleu(references, hypotheses)


def build_dataloaders(
    vocab: Vocabulary,
    splits: Dict[str, List[str]],
    image_to_caps: Dict[str, List[List[str]]],
    cfg: Config,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = CaptionDataset(splits["train"], image_to_caps, vocab, cfg, train=True)
    val_ds = CaptionDataset(splits["val"], image_to_caps, vocab, cfg, train=False)
    collate = make_collate_fn(vocab.pad_idx)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, collate_fn=collate, pin_memory=(cfg.resolve_device() == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate, pin_memory=(cfg.resolve_device() == "cuda"),
    )
    return train_loader, val_loader


def run_training(
    cfg: Config = config,
    epochs: Optional[int] = None,
    max_train_images: Optional[int] = None,
    bleu_eval_images: Optional[int] = 200,
    verbose: bool = True,
) -> Tuple[CaptioningModel, Vocabulary, Dict]:
    """High-level training entry point.

    ``max_train_images`` restricts the number of training images (used by the
    smoke-train). Returns ``(model, vocab, history)``.
    """
    cfg.ensure_dirs()
    set_seed(cfg.seed)
    device = cfg.resolve_device()
    epochs = epochs if epochs is not None else cfg.epochs

    # --- data ---
    splits, image_to_caps, stats = build_splits(cfg, save=True)
    if max_train_images is not None:
        splits = dict(splits)
        splits["train"] = splits["train"][:max_train_images]

    train_caps: List[List[str]] = []
    for img in splits["train"]:
        train_caps.extend(image_to_caps[img])
    vocab = Vocabulary.build(train_caps, min_word_freq=cfg.min_word_freq, cfg=cfg)
    vocab.save(cfg.vocab_path)
    if verbose:
        print(f"Device: {device} | vocab size: {len(vocab)} | "
              f"train images: {len(splits['train'])}")

    train_loader, val_loader = build_dataloaders(vocab, splits, image_to_caps, cfg)

    # --- model / optim ---
    model = CaptioningModel(len(vocab), cfg).to(device)
    model.vocab = vocab  # attach for inference convenience
    params = [{"params": filter(lambda p: p.requires_grad, model.decoder.parameters()),
               "lr": cfg.decoder_lr}]
    if cfg.fine_tune_encoder:
        params.append({"params": filter(lambda p: p.requires_grad, model.encoder.parameters()),
                       "lr": cfg.encoder_lr})
    optimizer = torch.optim.Adam(params)
    criterion = nn.CrossEntropyLoss().to(device)
    scaler = torch.cuda.amp.GradScaler() if (cfg.use_amp and device == "cuda") else None

    best_bleu4 = 0.0
    epochs_since_improvement = 0
    history: Dict = {"epochs": [], "stats": stats}

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, cfg, scaler, epoch
        )
        val_loss = validate(model, val_loader, criterion, device, cfg)
        bleu = evaluate_bleu(
            model, splits["val"], image_to_caps, vocab, device, cfg,
            max_images=bleu_eval_images,
        )
        bleu4 = bleu["BLEU-4"]
        dt = time.time() - t0

        if verbose:
            print(f"[epoch {epoch}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                  f"BLEU-4={bleu4:.4f} ({dt:.1f}s)")

        entry = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "bleu": bleu, "seconds": dt,
        }
        history["epochs"].append(entry)
        append_log(cfg.log_path, entry)

        improved = bleu4 > best_bleu4
        if improved:
            best_bleu4 = bleu4
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        save_checkpoint(
            os.path.join(cfg.checkpoint_dir, "last_model.pth"),
            epoch, model, optimizer, best_bleu4, epochs_since_improvement, cfg,
        )
        if improved:
            save_checkpoint(
                os.path.join(cfg.checkpoint_dir, "best_model.pth"),
                epoch, model, optimizer, best_bleu4, epochs_since_improvement, cfg,
            )

        if epochs_since_improvement >= cfg.early_stopping_patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (no improvement for "
                      f"{epochs_since_improvement} epochs).")
            break

    history["best_bleu4"] = best_bleu4
    return model, vocab, history


if __name__ == "__main__":
    run_training()
