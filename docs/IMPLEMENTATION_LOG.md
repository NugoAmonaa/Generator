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
