# ARCHITECTURE.md

## 1. Overall System Architecture

The system is an encoder-decoder with attention (Show, Attend and Tell). An image is
encoded into a spatial feature grid, attention selects relevant regions per step, and an
LSTM decoder emits words autoregressively.

```mermaid
graph TD
  Image[Input Image 3x224x224] --> Encoder["ResNet-50 backbone (frozen)"]
  Encoder --> Features["Feature grid 14x14x2048"]
  Features --> Reshape["Flatten to 196 x 2048"]
  Reshape --> Attention[Bahdanau Attention]
  Hidden[LSTM hidden state h_t] --> Attention
  Attention --> Context["Context vector z_t"]
  PrevWord["Embedded prev word"] --> DecoderCell[LSTM Cell]
  Context --> Gate["Gating scalar (sigmoid)"]
  Gate --> DecoderCell
  DecoderCell --> Hidden
  DecoderCell --> FC["Linear -> vocab logits"]
  FC --> Word[Next word]
  Word -. autoregress .-> PrevWord
  Word --> Caption[Generated Caption]
```

## 2. Encoder Design

- Backbone: `torchvision.models.resnet50(weights=IMAGENET1K_V2)`.
- Remove the final `avgpool` and `fc` layers; keep the convolutional trunk.
- Apply `AdaptiveAvgPool2d((14, 14))` so the spatial grid is fixed regardless of input
  size, producing `(B, 2048, 14, 14)`.
- Permute/reshape to `(B, 196, 2048)`: 196 "pixels", each a 2048-dim annotation vector.
- Parameters frozen by default; an optional `fine_tune()` unfreezes the last residual
  block (`layer4`).

## 3. Decoder Design

- Word embedding: `Embedding(vocab_size, embed_dim=256)`.
- `init_h`, `init_c`: linear layers map the mean annotation vector to the initial LSTM
  hidden and cell states.
- `LSTMCell(embed_dim + encoder_dim, decoder_dim=512)`.
- `f_beta`: linear + sigmoid produces a gating scalar that scales the context vector
  (lets the decoder decide how much visual info to use), as in the paper.
- `fc`: `Linear(decoder_dim, vocab_size)` produces word logits.
- Dropout applied before the final projection.

## 4. Attention Mechanism

Bahdanau (additive) soft attention. At step `t`:

```
e_{t,i} = v^T tanh(W_a a_i + W_h h_{t-1})      # alignment score per location i
alpha_{t,i} = softmax_i(e_{t,i})               # attention weights (sum to 1)
z_t = sum_i alpha_{t,i} * a_i                   # context vector
```

where `a_i` are the 196 annotation vectors and `h_{t-1}` is the previous LSTM hidden
state. `alpha` is a probability map over image regions and is also used for visualization.

## 5. Data Flow

```mermaid
flowchart LR
  raw["captions.txt + Images/"] --> prep[preprocess.py]
  prep --> splits["train/val/test splits (by image)"]
  splits --> vocab[vocabulary.py]
  vocab --> ds["CaptionDataset"]
  ds --> dl["DataLoader (collate, padding)"]
  dl --> model["Encoder + Attention + Decoder"]
```

## 6. Training Flow

```mermaid
flowchart TD
  batch["Batch: images, padded captions, lengths"] --> enc[Encoder]
  enc --> dec["Decoder (teacher forcing)"]
  dec --> logits[Word logits]
  logits --> loss["CrossEntropy on packed targets + attention regularization"]
  loss --> back[Backprop]
  back --> clip[Gradient clipping]
  clip --> step[Optimizer step]
  step --> val{Epoch end?}
  val -->|yes| evaluate["Validate: loss + BLEU-4"]
  evaluate --> ckpt{Best so far?}
  ckpt -->|yes| save[Save checkpoint]
  ckpt -->|no| patience[Increment early-stop counter]
```

## 7. Inference Flow

```mermaid
flowchart TD
  img[image_path] --> load["Load + transform image"]
  load --> enc[Encoder]
  enc --> init["Init LSTM state from mean features"]
  init --> loop{"Generate loop"}
  loop --> att[Attention -> context]
  att --> cell[LSTM step]
  cell --> pred[Predict next word]
  pred --> check{"<end> or max length?"}
  check -->|no| loop
  check -->|yes| detok["Detokenize -> caption string"]
```

Inference supports greedy decoding and beam search; beam search keeps the `k` most
probable partial sequences and returns the highest-scoring completed caption.
