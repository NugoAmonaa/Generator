"""Dataset, image transforms, and collate function for image captioning.

``CaptionDataset`` yields ``(image_tensor, caption_ids, length)`` for every
``(image, caption)`` pair (so each image contributes its 5 captions). The
``collate_fn`` pads captions to the longest in the batch and sorts by length
(descending) for ``pack_padded_sequence``.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from ..config import Config, config
from .vocabulary import Vocabulary


def get_transform(cfg: Config, train: bool) -> transforms.Compose:
    """Return torchvision transforms for training (augmented) or eval."""
    normalize = transforms.Normalize(mean=cfg.norm_mean, std=cfg.norm_std)
    if train:
        return transforms.Compose(
            [
                transforms.Resize(cfg.resize_size),
                transforms.RandomCrop(cfg.image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(cfg.resize_size),
            transforms.CenterCrop(cfg.image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )


class CaptionDataset(Dataset):
    """Flickr8k captioning dataset for one split.

    Parameters
    ----------
    image_ids: list of image filenames belonging to this split.
    image_to_caps: mapping ``image -> list of tokenized captions``.
    vocab: the shared :class:`Vocabulary`.
    cfg: project config (for paths, image size, max caption length).
    train: whether to apply training augmentation.
    transform: optional override transform.
    """

    def __init__(
        self,
        image_ids: List[str],
        image_to_caps: Dict[str, List[List[str]]],
        vocab: Vocabulary,
        cfg: Config = config,
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.cfg = cfg
        self.vocab = vocab
        self.images_dir = cfg.images_dir
        self.transform = transform if transform is not None else get_transform(cfg, train)

        # Flatten to (image, caption_tokens) pairs.
        self.samples: List[Tuple[str, List[str]]] = []
        max_len = cfg.max_caption_length - 2  # reserve <start>/<end>
        for img in image_ids:
            for tokens in image_to_caps.get(img, []):
                self.samples.append((img, tokens[:max_len]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img_name, tokens = self.samples[index]
        path = os.path.join(self.images_dir, img_name)
        image = Image.open(path).convert("RGB")
        image = self.transform(image)

        caption = torch.tensor(self.vocab.numericalize(tokens), dtype=torch.long)
        return image, caption, caption.size(0)

    # ----------------------------------------------------------- references
    def references_by_image(self) -> Dict[str, List[List[str]]]:
        """Return the set of reference captions per image (for BLEU/ROUGE)."""
        refs: Dict[str, List[List[str]]] = {}
        for img, tokens in self.samples:
            refs.setdefault(img, []).append(tokens)
        return refs


def make_collate_fn(pad_idx: int):
    """Create a collate_fn that pads captions and sorts the batch by length."""

    def collate_fn(
        batch: List[Tuple[torch.Tensor, torch.Tensor, int]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Sort by caption length (descending) for pack_padded_sequence.
        batch = sorted(batch, key=lambda x: x[2], reverse=True)
        images, captions, lengths = zip(*batch)

        images = torch.stack(images, dim=0)
        lengths = torch.tensor(lengths, dtype=torch.long)

        max_len = int(lengths.max().item())
        padded = torch.full((len(captions), max_len), pad_idx, dtype=torch.long)
        for i, cap in enumerate(captions):
            padded[i, : cap.size(0)] = cap

        return images, padded, lengths

    return collate_fn


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    from .preprocess import build_splits

    splits, image_to_caps, _ = build_splits(save=False)
    train_caps: List[List[str]] = []
    for img in splits["train"]:
        train_caps.extend(image_to_caps[img])
    vocab = Vocabulary.build(train_caps, min_word_freq=config.min_word_freq)

    ds = CaptionDataset(splits["val"], image_to_caps, vocab, config, train=False)
    print("Val dataset pairs:", len(ds))
    loader = DataLoader(
        ds, batch_size=4, shuffle=True, collate_fn=make_collate_fn(vocab.pad_idx)
    )
    images, captions, lengths = next(iter(loader))
    print("images:", tuple(images.shape))
    print("captions:", tuple(captions.shape))
    print("lengths:", lengths.tolist())
    print("decoded[0]:", vocab.decode(captions[0].tolist()))
