# The Visual Storyteller - Image Captioning

An image captioning system that takes an image and generates a natural-language
description. It implements the **Show, Attend and Tell** architecture in PyTorch:

- **Encoder:** pretrained **ResNet-50** (classification head removed) producing a
  `14 x 14 x 2048` spatial feature grid.
- **Attention:** **Bahdanau** (additive) soft attention over the 196 image regions.
- **Decoder:** an **LSTM** that generates the caption word by word, attending to the image
  at each step.

Trained and evaluated on the **Flickr8k** dataset (8,091 images, 5 captions each).

```mermaid
graph LR
  Image --> Encoder["ResNet-50 (frozen)"] --> Features --> Attention --> Decoder["LSTM"] --> Caption
```

## Repository Structure

```
.
├── caption_data/              # dataset (Images/ + captions.txt) - not committed
├── docs/                      # planning + living documentation (9 documents)
├── src/
│   ├── config.py              # central configuration
│   ├── data/                  # preprocess.py, vocabulary.py, dataset.py
│   ├── models/                # encoder.py, attention.py, decoder.py, caption_model.py
│   ├── train.py               # training + validation loop
│   ├── evaluate.py            # BLEU / ROUGE-L / METEOR
│   ├── inference.py           # generate_caption + beam search
│   └── utils.py               # checkpoints, metrics, attention visualization
├── notebooks/
│   ├── data_and_training.ipynb   # Notebook 1: data, model, training, save
│   └── inference.ipynb           # Notebook 2: generate_caption + analysis
├── outputs/                   # checkpoints, vocab.pkl, logs - not committed
├── requirements.txt
└── README.md
```

## Dataset

Place the provided dataset under `caption_data/`:

```
caption_data/
├── Images/                 # 8,091 .jpg files
└── captions.txt            # CSV: image,caption (5 rows per image)
```

The dataset images are not stored in the repository (see `.gitignore`).

## Setup

Requires Python 3.10+ (developed on 3.12).

1. (Recommended) create a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

2. Install PyTorch for your platform. For an NVIDIA GPU (CUDA 12.1):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only:

```bash
pip install torch torchvision
```

3. Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start (`run.py`)

A single command-line entry point wraps the whole workflow:

```bash
# Fast smoke-train (small subset) to verify everything works
python run.py train --smoke

# Full training (all images, early stopping)
python run.py train --epochs 20 --batch-size 32

# Caption a single image
python run.py caption caption_data/Images/1000268201_693b08cb0e.jpg

# Evaluate on the test split
python run.py evaluate --num-images 200
```

The notebooks below provide the same functionality with visualizations and are the
graded deliverables.

## How to Run (Notebooks)

### 1. Train (Notebook 1)

Open and run `notebooks/data_and_training.ipynb` top to bottom. It loads the data, builds
the vocabulary, defines the model, trains, plots the loss, and saves artifacts to
`outputs/`.

- A fast **smoke-train** runs by default (`SMOKE_TRAIN = True`: a small image subset, 2
  epochs) to verify the pipeline end to end.
- For a **full run**, set `SMOKE_TRAIN = False` in the training cell. This trains on all
  training images for `config.epochs` epochs with early stopping on validation BLEU-4.

You can also train from the command line:

```bash
python -m src.train
```

Artifacts produced in `outputs/`:

- `vocab.pkl` - the vocabulary
- `checkpoints/best_model.pth`, `checkpoints/last_model.pth`
- `final_model.pth` - convenient single-file artifact for inference
- `train_log.json` - per-epoch metrics

### 2. Inference (Notebook 2)

Open and run `notebooks/inference.ipynb`. It loads the saved model and vocabulary,
demonstrates captioning on **unseen test images**, visualizes attention, analyzes success
and failure cases, and reports BLEU / ROUGE-L / METEOR.

The required entry point (in `src/inference.py`):

```python
from src.inference import generate_caption
from src.models.caption_model import CaptioningModel
from src.data.vocabulary import Vocabulary
from src.utils import load_checkpoint
from src.config import config

vocab = Vocabulary.load(config.vocab_path)
model = CaptioningModel(len(vocab), config)
load_checkpoint(config.output_dir + "/final_model.pth", model, map_location=config.resolve_device())
model.vocab = vocab

caption = generate_caption("path/to/image.jpg", model)
print(caption)
```

## Configuration

All paths, model dimensions, and hyperparameters live in
[`src/config.py`](src/config.py) (`Config` dataclass). Notable defaults (tuned for a 6 GB
GPU): batch size 32, embedding 256, attention 512, decoder 512, frozen ResNet-50 encoder,
mixed precision on CUDA, beam size 3.

## Evaluation

Metrics are computed against the (up to) 5 human references per image:

- **BLEU-1..4** (NLTK, with smoothing) - BLEU-4 is the primary metric.
- **ROUGE-L** (rouge-score).
- **METEOR** (NLTK; requires `wordnet` data, downloaded automatically when available).

## Documentation

The `docs/` directory contains the full project documentation, kept in sync with the code:
`PROJECT_PLAN`, `TASKS`, `ARCHITECTURE`, `DATA_PIPELINE`, `MODEL_DESIGN`, `TRAINING_PLAN`,
`EVALUATION_PLAN`, `IMPLEMENTATION_LOG`, and `FINAL_REPORT_TEMPLATE`.

## Notes

- The committed model artifacts come from a short smoke-train, so captions are rough and
  contain `<unk>` tokens (the subset vocabulary is small). Run a full training
  (`SMOKE_TRAIN = False`) for fluent captions and meaningful BLEU scores.
- Training is reproducible via `config.seed`.

## License

For educational use as part of a course final project.
