# IMPLEMENTATION_LOG.md

A running log of development. A new entry is appended after each completed feature, with
the files changed, notes, and the next planned task. Kept in sync with `TASKS.md`.

---

## 2026-06-28 01:30

Completed:
- Phase 1 planning documentation: created the `docs/` directory and authored all nine
  planning documents (PROJECT_PLAN, TASKS, ARCHITECTURE, DATA_PIPELINE, MODEL_DESIGN,
  TRAINING_PLAN, EVALUATION_PLAN, IMPLEMENTATION_LOG, FINAL_REPORT_TEMPLATE).
- Confirmed dataset: Flickr8k, 8,091 images in `caption_data/Images/`, ~40,455 captions
  in `caption_data/captions.txt` (5 per image).
- Confirmed architecture decision (Show, Attend and Tell: ResNet-50 + Bahdanau attention
  + LSTM) and training scope (build full pipeline + smoke-train).

Files changed:
- docs/PROJECT_PLAN.md
- docs/TASKS.md
- docs/ARCHITECTURE.md
- docs/DATA_PIPELINE.md
- docs/MODEL_DESIGN.md
- docs/TRAINING_PLAN.md
- docs/EVALUATION_PLAN.md
- docs/IMPLEMENTATION_LOG.md
- docs/FINAL_REPORT_TEMPLATE.md

Notes:
- Target GPU has 6 GB VRAM, so the plan keeps the encoder frozen and batch sizes modest,
  with AMP mixed precision.
- Git repository to be initialized and the planning docs committed as the first commit.

Next task:
- Phase 2: create the project structure (`src/`, `notebooks/`, `outputs/`),
  `requirements.txt`, `.gitignore`, and `src/config.py`.

---

## 2026-06-28 01:35

Completed:
- Phase 2 project scaffolding: `src/` package with `data/` and `models/` subpackages,
  `requirements.txt`, and `.gitignore` (created in Phase 1).
- Implemented `src/config.py` with a `Config` dataclass centralizing all paths, model
  dimensions, and hyperparameters, plus `resolve_device()` and `ensure_dirs()` helpers.
- Verified config imports and resolves device (CPU until CUDA PyTorch is installed) and
  that `caption_data/Images/` is detected.

Files changed:
- requirements.txt
- src/__init__.py
- src/config.py
- src/data/__init__.py
- src/models/__init__.py

Notes:
- `num_workers` defaults to 0 for Windows/notebook safety.
- `use_amp` enables mixed precision when CUDA is present to fit the 6 GB GPU.

Next task:
- Phase 3: implement the data pipeline (caption preprocessing + split, vocabulary,
  CaptionDataset, transforms, and DataLoader collate).

---

## 2026-06-28 02:00

Completed:
- Phase 3 data pipeline: `preprocess.py` (clean/tokenize captions, verify mapping,
  image-level split -> 6473/809/809), `vocabulary.py` (freq-thresholded vocab,
  encode/decode, pickle), and `dataset.py` (`CaptionDataset`, train/eval transforms,
  length-sorted padding `collate_fn`).
- Phase 4 model: `encoder.py` (pretrained ResNet-50 -> 14x14x2048 annotations),
  `attention.py` (Bahdanau additive attention), `decoder.py` (LSTM decoder with
  attention, gating scalar, teacher forcing), and `caption_model.py` (full wrapper).
- Phase 5 training: `train.py` (`train_one_epoch`, `validate`, `evaluate_bleu`,
  `run_training` with early stopping + checkpointing + AMP), `evaluate.py` (BLEU-1..4,
  ROUGE-L, optional METEOR), and `utils.py` (seed, AverageMeter, checkpoint I/O, JSON
  logging, attention visualization).
- Phase 6 inference: `inference.py` with `generate_caption(image_path, model)`, greedy
  and beam-search decoding (length-normalized).
- Installed CUDA PyTorch 2.5.1+cu121; verified the RTX 3060 is detected.
- Ran an end-to-end smoke test on a tiny batch: data -> forward -> loss -> backward ->
  greedy/beam decode all succeed on GPU.

Files changed:
- src/data/dataset.py
- src/models/encoder.py, attention.py, decoder.py, caption_model.py
- src/train.py, src/evaluate.py, src/inference.py, src/utils.py

Notes:
- Loss combines packed cross-entropy with doubly-stochastic attention regularization.
- Untrained decode output is gibberish (expected); correctness verified by shapes,
  successful backward pass, and working decoders.

Next task:
- Phase 7: build `data_and_training.ipynb` and `inference.ipynb`, run a smoke-train, and
  save loadable artifacts.

---

## 2026-06-28 02:30

Completed:
- Phase 7 notebooks. `data_and_training.ipynb`: data loading + verification, vocabulary,
  dataloader preview, model definition with parameter counts, training (with a
  `SMOKE_TRAIN` toggle), loss/BLEU plots, and artifact saving. `inference.ipynb`: load
  artifacts, the required `generate_caption(image_path, model)` demo, a grid of captions
  on unseen test images, attention visualization, success/failure analysis, and corpus
  metrics (BLEU-1..4, ROUGE-L, METEOR).
- Ran the smoke-train via nbconvert (300 train images, 2 epochs, batch 16): train loss
  5.23 -> 4.62, val loss 4.63 -> 4.31, val BLEU-4 0.005 -> 0.078. Saved `vocab.pkl`,
  `best_model.pth`, `last_model.pth`, `final_model.pth`.
- Executed `inference.ipynb` end to end: captions generated for unseen images, attention
  maps rendered, metrics computed (BLEU-4 0.108, ROUGE-L 0.375, METEOR 0.242 on a 60-image
  test sample with the smoke model).
- Made `load_checkpoint` future-proof (`weights_only=False`) since checkpoints store a
  config dict.

Files changed:
- notebooks/data_and_training.ipynb
- notebooks/inference.ipynb
- src/utils.py

Notes:
- Smoke-train vocabulary is small (built from the 300-image subset), so captions contain
  `<unk>` tokens; this resolves with a full training run (`SMOKE_TRAIN = False`).

Next task:
- Phase 8: write the README with run instructions, final QA against the assignment
  checklist, and sync the documentation.

---

## 2026-06-28 02:45

Completed:
- Phase 8 finalization. Wrote `README.md` with project overview, structure, dataset
  setup, environment/installation steps, how to train (smoke vs full), how to run
  inference (including the `generate_caption` usage snippet), configuration, and
  evaluation notes.
- Final QA against the assignment checklist (all items satisfied):
  - Image-captioning system (image in -> sentence out): yes.
  - Uses the provided Flickr8k dataset: yes (8,091 images, 5 captions each).
  - Neural sequence generation conditioned on visual input: ResNet encoder + attention
    + LSTM decoder.
  - Notebook 1 (`data_and_training.ipynb`): data loading, model definition, training with
    loss progression, artifact saving - all present and executed.
  - Notebook 2 (`inference.ipynb`): `generate_caption(image_path, model) -> str`, demo on
    unseen images, success + failure analysis - all present and executed.
  - README + run instructions: present.
  - Incremental Git history with meaningful commits: yes.
  - Train-from-scratch and load-for-inference verified via the smoke-train + inference run.
- Verified all `src` modules import cleanly and there are no linter errors.

Files changed:
- README.md
- docs/TASKS.md
- docs/IMPLEMENTATION_LOG.md

Notes:
- The committed artifacts are from the smoke-train; set `SMOKE_TRAIN = False` for a full
  run to obtain fluent captions and stronger metrics.

Next task:
- None. Project deliverables complete. Optional: run full training and fill in
  `FINAL_REPORT_TEMPLATE.md` with final numbers.
