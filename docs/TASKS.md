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
- [ ] Caption preprocessing (clean text, lowercase, punctuation)
- [ ] Image-based train/val/test split
- [ ] Verify image-caption mapping
- [ ] Build vocabulary (min frequency, special tokens)
- [ ] Tokenizer (encode / decode)
- [ ] `CaptionDataset` class
- [ ] Image transforms / preprocessing
- [ ] DataLoader + collate function
- [ ] Commit data pipeline

## Phase 4 — Model
- [ ] CNN encoder (ResNet)
- [ ] Bahdanau attention
- [ ] LSTM decoder
- [ ] Full caption model wrapper
- [ ] Overfit-a-tiny-batch sanity check
- [ ] Commit model components

## Phase 5 — Training
- [ ] Training loop (teacher forcing, loss)
- [ ] Validation loop
- [ ] Metrics (BLEU-1..4, ROUGE-L, optional METEOR)
- [ ] Checkpoint saving / loading
- [ ] Early stopping
- [ ] Attention visualization utility
- [ ] Commit training pipeline

## Phase 6 — Inference
- [ ] `generate_caption(image_path, model) -> str`
- [ ] Greedy decoding
- [ ] Beam search decoding
- [ ] Commit inference module

## Phase 7 — Notebooks & Smoke Train
- [ ] `data_and_training.ipynb` (load, define, train, save)
- [ ] Smoke-train run (verify end-to-end, save artifacts)
- [ ] `inference.ipynb` (generate_caption, demo, analysis)
- [ ] Commit notebooks

## Phase 8 — Finalization
- [ ] Write README with run instructions
- [ ] Final QA against assignment checklist
- [ ] Sync TASKS.md and IMPLEMENTATION_LOG.md
- [ ] Cleanup
- [ ] Final commit
