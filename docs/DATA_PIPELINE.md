# DATA_PIPELINE.md

## 1. Dataset Format

- **Images:** `caption_data/Images/*.jpg` — 8,091 JPEG files (Flickr8k).
- **Captions:** `caption_data/captions.txt` — CSV with a header `image,caption` and
  ~40,455 rows; each image appears in 5 rows (5 human captions).

Example rows:

```
image,caption
1000268201_693b08cb0e.jpg,A child in a pink dress is climbing up a set of stairs in an entry way .
1000268201_693b08cb0e.jpg,A girl going into a wooden building .
```

## 2. Pipeline Overview

```mermaid
flowchart LR
  csv["captions.txt"] --> parse["Parse CSV"]
  parse --> clean["Clean captions"]
  clean --> group["Group captions by image"]
  group --> split["Split by image -> train/val/test"]
  split --> vocabbuild["Build vocab (train only)"]
  vocabbuild --> encode["Encode captions to token ids"]
  encode --> dataset["CaptionDataset"]
  imgs["Images/*.jpg"] --> transform["Resize/Crop/Normalize"]
  transform --> dataset
  dataset --> loader["DataLoader + collate"]
```

## 3. Image Preprocessing

Training transforms (torchvision):
- `Resize(256)`
- `RandomCrop(224)`
- `RandomHorizontalFlip()`
- `ToTensor()`
- `Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])` (ImageNet stats,
  required by the pretrained ResNet).

Validation/inference transforms:
- `Resize(256)` -> `CenterCrop(224)` -> `ToTensor()` -> `Normalize(...)`.

## 4. Caption Preprocessing

For each caption:
1. Lowercase.
2. Strip surrounding whitespace.
3. Remove punctuation / non-alphabetic noise (keep word tokens).
4. Collapse repeated whitespace.
5. Whitespace tokenize into words.
6. Wrap with special tokens: `<start> ... <end>`.

Captions longer than `max_caption_length` (default 50 tokens including specials) are
filtered or truncated to bound memory.

## 5. Vocabulary Creation

- Built **only from the training split** to avoid leakage.
- Count word frequencies; keep words with `count >= min_word_freq` (default 5).
- Special tokens with fixed indices: `<pad>=0`, `<start>=1`, `<end>=2`, `<unk>=3`.
- Out-of-vocabulary words map to `<unk>`.
- Serialized to `outputs/vocab.pkl` for reuse in inference.

## 6. Tokenization

- `encode(caption) -> [ids]`: tokens to integer ids, unknown -> `<unk>`.
- `decode(ids) -> str`: ids back to words, skipping `<pad>`/`<start>`/`<end>`.
- `numericalize` adds `<start>`/`<end>` around the token ids.

## 7. Data Augmentation

- Random crop + horizontal flip on training images (above).
- Caption-level augmentation is implicit: each image contributes 5 captions, so the
  dataset iterates over `(image, caption)` pairs, giving 5x effective samples per image.

## 8. Batch Generation

`CaptionDataset.__getitem__` returns `(image_tensor, caption_ids, length)`.

Custom `collate_fn`:
1. Sort the batch by caption length (descending) — convenient for `pack_padded_sequence`.
2. Stack images into `(B, 3, 224, 224)`.
3. Pad captions to the longest in the batch with `<pad>` -> `(B, T)`.
4. Return lengths as a tensor for packing/masking.

```mermaid
flowchart TD
  items["List of (image, caption_ids, len)"] --> sort["Sort by len desc"]
  sort --> stackimg["Stack images -> B x 3 x 224 x 224"]
  sort --> pad["Pad captions -> B x T"]
  sort --> lens["Lengths tensor -> B"]
  stackimg --> batch[Batch]
  pad --> batch
  lens --> batch
```

## 9. Verification Checks

- Every caption's `image` exists in `caption_data/Images/`.
- Count images with fewer/more than 5 captions and report.
- Confirm splits are disjoint at the **image** level.
- Print vocabulary size and token coverage on the validation set.
