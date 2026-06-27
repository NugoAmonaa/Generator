# MODEL_DESIGN.md

## 1. Why This Encoder (ResNet-50)

- **Transfer learning:** ImageNet-pretrained ResNet-50 already encodes rich object and
  texture features, which is critical given Flickr8k's small size (~6k training images).
  Training a CNN from scratch would overfit and underperform.
- **Spatial features for attention:** removing the global pooling head preserves a
  `14 x 14` spatial grid, giving attention 196 locations to attend over.
- **Hardware fit:** ResNet-50 (vs ResNet-101/152) keeps memory within the 6 GB GPU budget
  while remaining a strong backbone. Encoder is **frozen** by default, so its activations
  can be computed without storing gradients.

## 2. Why This Decoder (LSTM with Attention)

- LSTMs handle variable-length sequence generation with stable gradients and are the
  canonical choice in Show, Attend and Tell.
- Per-step **soft attention** lets the decoder ground each word in specific image regions,
  improving faithfulness and enabling interpretable attention maps.
- A single LSTM layer is sufficient for Flickr8k and avoids overfitting; depth can be
  added later if needed.

## 3. Dimensions and Hyperparameters

| Component | Value | Notes |
|-----------|-------|-------|
| Encoder output channels | 2048 | ResNet-50 final conv |
| Encoder spatial grid | 14 x 14 (196 locations) | via `AdaptiveAvgPool2d` |
| Embedding dim | 256 | word embeddings |
| Attention dim | 512 | hidden size of alignment MLP |
| Decoder (LSTM) dim | 512 | hidden/cell size |
| Dropout | 0.5 | before output projection |
| Vocab min word freq | 5 | OOV -> `<unk>` |
| Max caption length | 50 | including `<start>`/`<end>` |

## 4. Attention Mechanism

Bahdanau additive attention (see [ARCHITECTURE.md](ARCHITECTURE.md) section 4). The
alignment network has separate linear maps for the annotation vectors and the decoder
hidden state, combined with `tanh` and projected to a scalar score per location, then
softmaxed. The resulting weights produce a context vector and double as the visualization
heatmap.

## 5. Loss Function

- **Primary:** token-level cross-entropy between predicted logits and the gold next word,
  computed only over non-`<pad>` positions (via `pack_padded_sequence` targets).
- **Doubly stochastic attention regularization:** add `alpha_c * sum_i (1 - sum_t alpha_{t,i})^2`,
  encouraging the model to pay roughly equal total attention to every image location over
  the course of a caption (as in the paper). Default `alpha_c = 1.0`.

## 6. Optimizer

- **Adam** for the decoder, learning rate `4e-4`.
- If the encoder is fine-tuned, a separate Adam group with lr `1e-4`.
- Gradient clipping at norm `5.0` to stabilize LSTM training.

## 7. Learning Rate Scheduler

- `ReduceLROnPlateau` on validation BLEU-4 (mode `max`), factor `0.8`, patience `2`.
- Alternative documented for full runs: step decay (multiply by 0.8 every few epochs once
  validation BLEU stops improving).

## 8. Regularization Summary

- Dropout (0.5) before the vocabulary projection.
- Doubly stochastic attention penalty.
- Image augmentation (random crop + flip).
- Early stopping on validation BLEU-4 with a patience window.

## 9. Parameter Initialization

- Embedding and linear layers use PyTorch defaults (uniform/Kaiming as applicable);
  the embedding is initialized uniformly in `[-0.1, 0.1]`.
- Encoder retains pretrained ImageNet weights.

## 10. Model Diagram

```mermaid
graph LR
  subgraph enc [Encoder]
    R["ResNet-50 trunk"] --> P["AdaptiveAvgPool 14x14"] --> A["Annotations 196x2048"]
  end
  subgraph dec [Decoder step t]
    H0["h_{t-1}"] --> ATT[Attention]
    A --> ATT
    ATT --> Z["context z_t"]
    Z --> BETA["gate beta"]
    E["embed(y_{t-1})"] --> LSTM[LSTMCell]
    BETA --> LSTM
    LSTM --> H1["h_t"]
    H1 --> OUT["Linear -> softmax -> y_t"]
  end
```
