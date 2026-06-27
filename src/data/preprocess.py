"""Caption preprocessing and dataset splitting.

Responsibilities:
  - Parse the ``captions.txt`` CSV (``image,caption`` rows, 5 captions per image).
  - Clean caption text (lowercase, strip punctuation, collapse whitespace).
  - Group captions by image and verify the image-caption mapping.
  - Split by *image* (never by caption row) into train / val / test, saved to JSON.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
from collections import defaultdict
from typing import Dict, List, Tuple

from ..config import Config, config

# Keep only letters and apostrophes; everything else becomes a separator.
_NON_WORD = re.compile(r"[^a-z']+")


def clean_caption(text: str) -> List[str]:
    """Lowercase, strip punctuation, and tokenize a caption into word tokens.

    Returns a list of word tokens (no special tokens added here).
    """
    text = text.lower().strip()
    text = _NON_WORD.sub(" ", text)
    tokens = [t for t in text.split() if t]
    return tokens


def load_captions(captions_file: str) -> Dict[str, List[List[str]]]:
    """Load and clean captions, grouped by image filename.

    Returns a dict mapping ``image_filename -> list of tokenized captions``.
    Handles the standard ``image,caption`` header and is robust to commas inside
    captions by splitting only on the first comma.
    """
    image_to_caps: Dict[str, List[List[str]]] = defaultdict(list)

    with open(captions_file, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        # If the first row is not the expected header, treat it as data.
        if header is not None and not (
            len(header) >= 2 and header[0].strip().lower() == "image"
        ):
            _ingest_row(header, image_to_caps)
        for row in reader:
            _ingest_row(row, image_to_caps)

    return dict(image_to_caps)


def _ingest_row(row: List[str], image_to_caps: Dict[str, List[List[str]]]) -> None:
    if not row:
        return
    if len(row) == 1:
        # Fallback: split on first comma manually.
        if "," not in row[0]:
            return
        image, caption = row[0].split(",", 1)
    else:
        image = row[0]
        caption = ",".join(row[1:])  # rejoin any commas inside the caption
    image = image.strip()
    tokens = clean_caption(caption)
    if image and tokens:
        image_to_caps[image].append(tokens)


def verify_mapping(
    image_to_caps: Dict[str, List[List[str]]], images_dir: str
) -> Dict[str, int]:
    """Verify that every captioned image exists on disk and report statistics."""
    missing = [img for img in image_to_caps if not os.path.exists(os.path.join(images_dir, img))]
    cap_counts = [len(caps) for caps in image_to_caps.values()]
    stats = {
        "num_images": len(image_to_caps),
        "num_captions": sum(cap_counts),
        "missing_images": len(missing),
        "min_caps_per_image": min(cap_counts) if cap_counts else 0,
        "max_caps_per_image": max(cap_counts) if cap_counts else 0,
    }
    if missing:
        stats["example_missing"] = missing[:5]
    return stats


def split_images(
    image_to_caps: Dict[str, List[List[str]]],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> Dict[str, List[str]]:
    """Split image filenames into train/val/test (disjoint at the image level)."""
    images = sorted(image_to_caps.keys())
    rng = random.Random(seed)
    rng.shuffle(images)

    n = len(images)
    n_test = int(n * test_fraction)
    n_val = int(n * val_fraction)

    test = images[:n_test]
    val = images[n_test : n_test + n_val]
    train = images[n_test + n_val :]

    return {"train": train, "val": val, "test": test}


def build_splits(
    cfg: Config = config, save: bool = True
) -> Tuple[Dict[str, List[str]], Dict[str, List[List[str]]], Dict[str, int]]:
    """End-to-end: load captions, verify, split by image, optionally persist to JSON.

    Returns ``(splits, image_to_caps, stats)``.
    """
    image_to_caps = load_captions(cfg.captions_file)
    stats = verify_mapping(image_to_caps, cfg.images_dir)
    splits = split_images(
        image_to_caps, cfg.val_fraction, cfg.test_fraction, cfg.seed
    )

    if save:
        cfg.ensure_dirs()
        with open(cfg.splits_path, "w", encoding="utf-8") as f:
            json.dump(splits, f)

    return splits, image_to_caps, stats


def load_splits(cfg: Config = config) -> Dict[str, List[str]]:
    """Load previously saved splits from JSON."""
    with open(cfg.splits_path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    splits, image_to_caps, stats = build_splits(save=False)
    print("Dataset statistics:", stats)
    print(
        "Split sizes -> train: {} | val: {} | test: {}".format(
            len(splits["train"]), len(splits["val"]), len(splits["test"])
        )
    )
