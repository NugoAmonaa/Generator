# TRAINING_PLAN.md

## 1. Training Strategy

- Encoder-decoder trained with **teacher forcing**: the gold previous word is fed at each
  decoder step.
- Encoder **frozen** (transfer learning); only the attention + decoder are trained by
  default. Optional encoder fine-tuning of `layer4` after the decoder warms up.
- Mixed precision (`torch.cuda.amp`) is used when CUDA is available to reduce memory and
  speed up training on the 6 GB GPU.
- Per-step loss is cross-entropy over packed (non-padded) targets plus a doubly stochastic
  attention penalty.

## 2. Validation Strategy

- After each epoch, run the validation split:
  - Compute teacher-forced validation **loss**.
  - Generate captions (greedy) and compute **BLEU-4** against the (up to) 5 references per
    image. BLEU-4 is the model-selection metric.
- Validation generation uses the eval transforms (center crop, no flip).

## 3. Early Stopping

- Track best validation BLEU-4.
- Patience: stop if BLEU-4 does not improve for `early_stopping_patience` (default 5)
  consecutive epochs.
- Keep the checkpoint with the best validation BLEU-4 as `best_model.pth`.

## 4. Checkpoint Saving

Each checkpoint (`outputs/checkpoints/`) stores:
- epoch, encoder/decoder `state_dict`, optimizer `state_dict`,
- best validation BLEU-4, early-stop counter,
- a reference to the vocabulary file (`outputs/vocab.pkl`).

Saved as `last_model.pth` every epoch and `best_model.pth` when BLEU-4 improves.

## 5. Metrics

- **Training:** running cross-entropy loss, perplexity, top-5 token accuracy.
- **Validation:** loss, BLEU-1..4 (BLEU-4 primary), ROUGE-L; METEOR optional.
- See [EVALUATION_PLAN.md](EVALUATION_PLAN.md) for definitions.

## 6. Epoch Schedule

| Setting | Smoke-train (this build) | Full run (user) |
|---------|--------------------------|-----------------|
| Epochs | 1-2 | 15-30 (with early stopping) |
| Data | small subset of images | full train split |
| Batch size | 8-16 | 32 |
| Goal | prove end-to-end + save artifacts | converge to good BLEU-4 |

## 7. Hyperparameters (defaults)

- Batch size: 32 (reduce to 8-16 on low VRAM).
- Decoder LR: `4e-4`; Encoder fine-tune LR: `1e-4`.
- Gradient clip norm: `5.0`.
- Attention regularization weight `alpha_c`: `1.0`.
- Dropout: `0.5`.
- Optimizer: Adam.
- Scheduler: `ReduceLROnPlateau` on val BLEU-4.

## 8. Hardware Requirements

- **Minimum:** any CUDA GPU with >= 4 GB (batch size 8-16) or CPU for smoke-train only.
- **Recommended:** GPU with >= 8 GB for batch size 32 and faster epochs.
- **This machine:** NVIDIA RTX 3060 Laptop, 6 GB VRAM — use batch 16-24 with AMP.

## 9. Expected Training Time

- Smoke-train (subset, 1-2 epochs): a few minutes.
- Full run on Flickr8k (RTX 3060 6 GB, batch ~16-24, frozen encoder): roughly
  3-8 minutes per epoch; 15-30 epochs => about 1-4 hours wall-clock. Precomputing encoder
  features can cut per-epoch time substantially.

## 10. Reproducibility

- Set global seeds (`random`, `numpy`, `torch`) from `config.seed`.
- Persist `vocab.pkl` and config so training can be resumed and inference matches.
