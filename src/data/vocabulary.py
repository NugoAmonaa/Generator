"""Vocabulary: word<->index mapping with frequency thresholding and special tokens.

The vocabulary is built from the *training* captions only to avoid leakage. Words seen
fewer than ``min_word_freq`` times map to ``<unk>``. Special tokens have fixed indices:
``<pad>=0``, ``<start>=1``, ``<end>=2``, ``<unk>=3``.
"""

from __future__ import annotations

import pickle
from collections import Counter
from typing import Dict, List

from ..config import Config, config


class Vocabulary:
    def __init__(
        self,
        pad_token: str = "<pad>",
        start_token: str = "<start>",
        end_token: str = "<end>",
        unk_token: str = "<unk>",
    ) -> None:
        self.pad_token = pad_token
        self.start_token = start_token
        self.end_token = end_token
        self.unk_token = unk_token

        # Fixed-index special tokens.
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        for tok in (pad_token, start_token, end_token, unk_token):
            self._add_word(tok)

    # ------------------------------------------------------------------ build
    def _add_word(self, word: str) -> int:
        if word not in self.word2idx:
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        return self.word2idx[word]

    @classmethod
    def build(cls, tokenized_captions: List[List[str]], min_word_freq: int = 5,
              cfg: Config = config) -> "Vocabulary":
        """Build a vocabulary from a list of tokenized captions (training split)."""
        vocab = cls(cfg.pad_token, cfg.start_token, cfg.end_token, cfg.unk_token)
        counter: Counter = Counter()
        for tokens in tokenized_captions:
            counter.update(tokens)
        for word, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
            if count >= min_word_freq:
                vocab._add_word(word)
        return vocab

    # ----------------------------------------------------------- convenience
    @property
    def pad_idx(self) -> int:
        return self.word2idx[self.pad_token]

    @property
    def start_idx(self) -> int:
        return self.word2idx[self.start_token]

    @property
    def end_idx(self) -> int:
        return self.word2idx[self.end_token]

    @property
    def unk_idx(self) -> int:
        return self.word2idx[self.unk_token]

    def __len__(self) -> int:
        return len(self.word2idx)

    # ------------------------------------------------------------ tokenizing
    def encode(self, tokens: List[str]) -> List[int]:
        """Map word tokens to ids (unknown -> <unk>), without special wrapping."""
        unk = self.unk_idx
        return [self.word2idx.get(t, unk) for t in tokens]

    def numericalize(self, tokens: List[str]) -> List[int]:
        """Encode and wrap with <start> ... <end>."""
        return [self.start_idx] + self.encode(tokens) + [self.end_idx]

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Map ids back to a caption string, optionally dropping special tokens."""
        specials = {self.pad_idx, self.start_idx, self.end_idx}
        words: List[str] = []
        for i in ids:
            if skip_special and i in specials:
                continue
            words.append(self.idx2word.get(int(i), self.unk_token))
        return " ".join(words)

    # ----------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "Vocabulary":
        with open(path, "rb") as f:
            return pickle.load(f)


if __name__ == "__main__":
    from .preprocess import build_splits

    splits, image_to_caps, _ = build_splits(save=False)
    train_caps: List[List[str]] = []
    for img in splits["train"]:
        train_caps.extend(image_to_caps[img])
    vocab = Vocabulary.build(train_caps, min_word_freq=config.min_word_freq)
    print("Vocabulary size:", len(vocab))
    sample = ["a", "dog", "runs", "through", "the", "snow", "zzzqqq"]
    ids = vocab.numericalize(sample)
    print("Encoded:", ids)
    print("Decoded:", vocab.decode(ids))
