# TASKS.md

Task checklist for the project. Items are ticked (`[x]`) as they are completed during
development and kept in sync with `IMPLEMENTATION_LOG.md`.

## Phase 1 — Planning
- [x] Create `docs/` planning directory
- [x] Write PROJECT_PLAN.md
- [x] Write TASKS.md
- [x] Write ARCHITECTURE.md
- [x] Write DATA_PIPELINE.md
- [x] Write MODEL_DESIGN.md
- [x] Write TRAINING_PLAN.md
- [x] Write EVALUATION_PLAN.md
- [x] Write IMPLEMENTATION_LOG.md
- [x] Write FINAL_REPORT_TEMPLATE.md
- [x] Initialize Git repository
- [x] First commit (planning docs)

## Phase 2 — Project Setup
- [x] Create project folder structure (`src/`, `notebooks/`, `outputs/`)
- [x] Write `requirements.txt`
- [x] Write `.gitignore`
- [x] Implement `src/config.py`
- [x] Commit project scaffolding

## Phase 3 — Data Pipeline
- [x] Caption preprocessing (clean text, lowercase, punctuation)
- [x] Image-based train/val/test split
- [x] Verify image-caption mapping
- [x] Build vocabulary (min frequency, special tokens)
- [x] Tokenizer (encode / decode)
- [x] `CaptionDataset` class
- [x] Image transforms / preprocessing
- [x] DataLoader + collate function
- [x] Commit data pipeline

## Phase 4 — Model
- [x] CNN encoder (ResNet)
- [x] Bahdanau attention
- [x] LSTM decoder
- [x] Full caption model wrapper
- [x] Overfit-a-tiny-batch sanity check
- [x] Commit model components

## Phase 5 — Training
- [x] Training loop (teacher forcing, loss)
- [x] Validation loop
- [x] Metrics (BLEU-1..4, ROUGE-L, optional METEOR)
- [x] Checkpoint saving / loading
- [x] Early stopping
- [x] Attention visualization utility
- [x] Commit training pipeline

## Phase 6 — Inference
- [x] `generate_caption(image_path, model) -> str`
- [x] Greedy decoding
- [x] Beam search decoding
- [x] Commit inference module

## Phase 7 — Notebooks & Smoke Train
- [x] `data_and_training.ipynb` (load, define, train, save)
- [x] Smoke-train run (verify end-to-end, save artifacts)
- [x] `inference.ipynb` (generate_caption, demo, analysis)
- [x] Commit notebooks

## Phase 8 — Finalization
- [ ] Write README with run instructions
- [ ] Final QA against assignment checklist
- [ ] Sync TASKS.md and IMPLEMENTATION_LOG.md
- [ ] Cleanup
- [ ] Final commit
