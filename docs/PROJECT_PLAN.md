# PROJECT_PLAN.md

## 1. Project Overview

**The Visual Storyteller** is an image captioning system: given an image, the model
produces a natural-language sentence describing it. The task bridges two modalities,
vision and language, by combining a convolutional image encoder with a recurrent
language decoder connected through a soft attention mechanism.

The implementation follows the **Show, Attend and Tell** architecture
(Xu et al., 2015): a pretrained CNN extracts a spatial grid of image features, a
Bahdanau attention module learns where to "look" at each decoding step, and an LSTM
decoder generates the caption one word at a time.

- **Dataset:** Flickr8k (provided as `caption_data/`), 8,091 images, 5 captions each.
- **Framework:** PyTorch + torchvision.
- **Deliverables:** `notebooks/data_and_training.ipynb`, `notebooks/inference.ipynb`,
  a `README.md`, and an incremental Git history.

## 2. Assignment Requirements Checklist

| # | Requirement | Where it is satisfied |
|---|-------------|-----------------------|
| 1 | System performs image captioning (image in -> sentence out) | `src/models/`, `src/inference.py` |
| 2 | Work with the provided dataset (8,000 images, 5 captions each) | `caption_data/`, `src/data/` |
| 3 | Neural network for sequence generation conditioned on visual input | Encoder + Attention + Decoder |
| 4 | Model accepts an image | `Encoder.forward`, `generate_caption` |
| 5 | Model outputs a word sequence (sentence) | `Decoder`, beam/greedy search |
| 6 | Notebook 1 `data_and_training.ipynb`: data loading | Data loading section |
| 7 | Notebook 1: model definition | Model definition section |
| 8 | Notebook 1: training with loss progression | Training section |
| 9 | Notebook 1: save model artifacts | Checkpoint save section |
| 10 | Notebook 2 `inference.ipynb`: `generate_caption(image_path, model) -> str` | Inference section |
| 11 | Notebook 2: demonstration on unseen test images | Demo section |
| 12 | Notebook 2: successful + failure case analysis | Analysis section |
| 13 | README + run instructions | `README.md` |
| 14 | Incremental Git history (no single large commit) | Git log |

## 3. Selected Technologies

- **Language:** Python 3.12
- **Deep learning:** PyTorch, torchvision (pretrained ResNet)
- **NLP / metrics:** NLTK (tokenization, BLEU, METEOR), rouge-score (ROUGE-L)
- **Imaging:** Pillow
- **Utilities:** numpy, tqdm, matplotlib
- **Notebooks:** Jupyter

## 4. Model Architecture Decision

We use **Show, Attend and Tell**:

- **Encoder:** pretrained **ResNet-50** with the classification head removed, producing a
  `14 x 14 x 2048` spatial feature grid. Frozen by default (transfer learning) to fit a
  6 GB GPU; optional fine-tuning of the last block is supported.
- **Attention:** **Bahdanau (additive) soft attention** over the 196 spatial locations,
  computing a context vector at each decoding step.
- **Decoder:** single-layer **LSTM** with word embeddings, a gating scalar on the context
  vector, and a linear projection to vocabulary logits. Trained with teacher forcing.

Rationale and full justification live in [MODEL_DESIGN.md](MODEL_DESIGN.md).

## 5. Folder Structure

```
Generator/
├── caption_data/              # provided dataset (gitignored images)
│   ├── Images/                # 8,091 .jpg files
│   └── captions.txt           # image,caption CSV (~40,455 rows)
├── docs/                      # planning + living documentation
├── src/
│   ├── config.py              # central configuration
│   ├── data/
│   │   ├── preprocess.py      # caption cleaning + train/val/test split
│   │   ├── vocabulary.py      # vocab build + encode/decode
│   │   └── dataset.py         # CaptionDataset + transforms + collate
│   ├── models/
│   │   ├── encoder.py         # ResNet encoder
│   │   ├── attention.py       # Bahdanau attention
│   │   ├── decoder.py         # LSTM decoder with attention
│   │   └── caption_model.py   # encoder + decoder wrapper
│   ├── train.py               # training + validation loop
│   ├── evaluate.py            # BLEU / ROUGE / METEOR
│   ├── inference.py           # generate_caption + beam search
│   └── utils.py               # checkpoints, metrics, visualization
├── notebooks/
│   ├── data_and_training.ipynb
│   └── inference.ipynb
├── outputs/                   # checkpoints, vocab.pkl, logs (gitignored)
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Development Roadmap

1. Phase 1 — Planning documentation (this `docs/` directory).
2. Phase 2 — Project scaffolding, dependencies, configuration.
3. Phase 3 — Data pipeline (preprocessing, vocabulary, dataset, dataloader).
4. Phase 4 — Model (encoder, attention, decoder, full model).
5. Phase 5 — Training (loop, validation, metrics, checkpointing, visualization).
6. Phase 6 — Inference (`generate_caption`, beam search).
7. Phase 7 — Notebooks, smoke-train, README.
8. Phase 8 — Final QA and documentation sync.

## 7. Milestones

- **M1:** Documentation complete, repository initialized.
- **M2:** Data pipeline produces batches of `(image, caption, length)`.
- **M3:** Model performs a forward pass and overfits a tiny batch.
- **M4:** Training loop runs, loss decreases, checkpoints are saved.
- **M5:** `generate_caption` produces a caption for an unseen image.
- **M6:** Both notebooks execute end to end; README complete.

## 8. Estimated Implementation Order

Matches the 22-step order in the assignment workflow: folder structure ->
configuration -> dataset loader -> image preprocessing -> caption preprocessing ->
vocabulary -> tokenizer -> dataset class -> dataloader -> encoder -> attention ->
decoder -> full model -> training loop -> validation -> metrics -> checkpointing ->
visualization -> inference -> notebook polishing -> README -> final testing.

## 9. Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| 6 GB GPU VRAM limit | OOM during training | Frozen ResNet, batch ~32, AMP mixed precision, optional precomputed features |
| PyTorch not installed / CUDA mismatch | Cannot train | Install CUDA build; verify `torch.cuda.is_available()`; CPU fallback for smoke-train |
| Long full-convergence training | Exceeds session time | Smoke-train only here; document full-run command in README |
| Rare-word sparsity | Poor generation | Min word-frequency threshold + `<unk>` token |
| Data leakage across splits | Inflated metrics | Split by **image**, never by caption row |

## 10. Future Improvements

- Replace LSTM decoder with a Transformer decoder.
- Fine-tune the encoder end to end after warm-up.
- Add CIDEr and SPICE metrics.
- Beam search with length normalization and diverse beam groups.
- Train on larger datasets (Flickr30k, MS-COCO) for stronger captions.
- Self-critical sequence training (CIDEr optimization via RL).
