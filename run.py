"""Simple command-line entry point for the image captioning project.

Examples
--------
Smoke-train (fast, small subset) to verify everything works:
    python run.py train --smoke

Full training on all images:
    python run.py train --epochs 20 --batch-size 32

Generate a caption for a single image:
    python run.py caption caption_data/Images/1000268201_693b08cb0e.jpg

Evaluate the trained model on the test split:
    python run.py evaluate --num-images 200
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Ensure the project root is importable when run as `python run.py`.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config import config


# --------------------------------------------------------------------------- train
def cmd_train(args: argparse.Namespace) -> None:
    from src.train import run_training

    if args.batch_size:
        config.batch_size = args.batch_size

    if args.smoke:
        config.batch_size = args.batch_size or 16
        epochs = args.epochs or 2
        max_train_images = args.max_train_images or 300
        bleu_eval_images = 100
        print(">> Smoke-train: small subset, fast end-to-end check.")
    else:
        epochs = args.epochs or config.epochs
        max_train_images = args.max_train_images  # None -> all images
        bleu_eval_images = 400
        print(">> Full training run.")

    model, vocab, history = run_training(
        cfg=config,
        epochs=epochs,
        max_train_images=max_train_images,
        bleu_eval_images=bleu_eval_images,
        verbose=True,
    )

    from src.utils import save_checkpoint

    final_path = os.path.join(config.output_dir, "final_model.pth")
    save_checkpoint(final_path, len(history["epochs"]), model, None,
                    history["best_bleu4"], 0, config)
    print(f"\nBest validation BLEU-4: {history['best_bleu4']:.4f}")
    print(f"Saved final model -> {final_path}")
    print(f"Saved vocabulary  -> {config.vocab_path}")


# ------------------------------------------------------------------------- caption
def _load_model_for_inference():
    import torch  # noqa: F401

    from src.data.vocabulary import Vocabulary
    from src.models.caption_model import CaptioningModel
    from src.utils import load_checkpoint

    if not os.path.exists(config.vocab_path):
        raise FileNotFoundError(
            f"Vocabulary not found at {config.vocab_path}. Train first: python run.py train --smoke"
        )

    vocab = Vocabulary.load(config.vocab_path)
    candidates = [
        os.path.join(config.output_dir, "final_model.pth"),
        os.path.join(config.checkpoint_dir, "best_model.pth"),
        os.path.join(config.checkpoint_dir, "last_model.pth"),
    ]
    ckpt = next((p for p in candidates if os.path.exists(p)), None)
    if ckpt is None:
        raise FileNotFoundError(
            "No checkpoint found in outputs/. Train first: python run.py train --smoke"
        )

    device = config.resolve_device()
    model = CaptioningModel(len(vocab), config).to(device)
    load_checkpoint(ckpt, model, map_location=device)
    model.vocab = vocab
    model.eval()
    return model, vocab, ckpt


def cmd_caption(args: argparse.Namespace) -> None:
    from src.inference import generate_caption

    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    model, _, ckpt = _load_model_for_inference()
    if args.beam_size is not None:
        config.beam_size = args.beam_size

    caption = generate_caption(args.image, model)
    print(f"Checkpoint: {ckpt}")
    print(f"Image:      {args.image}")
    print(f"Caption:    {caption}")


# ------------------------------------------------------------------------ evaluate
def cmd_evaluate(args: argparse.Namespace) -> None:
    from src.data.preprocess import load_captions
    from src.evaluate import evaluate_all
    from src.inference import generate_caption

    model, _, ckpt = _load_model_for_inference()

    if not os.path.exists(config.splits_path):
        raise FileNotFoundError(
            "splits.json not found. Train first: python run.py train --smoke"
        )
    with open(config.splits_path, encoding="utf-8") as f:
        splits = json.load(f)

    all_caps = load_captions(config.captions_file)
    test_images = splits["test"]
    if args.num_images:
        test_images = test_images[: args.num_images]

    references, hypotheses = [], []
    for i, name in enumerate(test_images, 1):
        path = os.path.join(config.images_dir, name)
        hypotheses.append(generate_caption(path, model).split())
        references.append(all_caps[name])
        if i % 25 == 0:
            print(f"  scored {i}/{len(test_images)} images...")

    scores = evaluate_all(references, hypotheses, include_meteor=True)
    print(f"\nMetrics over {len(test_images)} test images (checkpoint: {os.path.basename(ckpt)}):")
    for name, val in scores.items():
        print(f"  {name:8s}: {val:.4f}")


# ---------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Image captioning (Show, Attend and Tell) - simple runner.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train the model.")
    p_train.add_argument("--smoke", action="store_true",
                         help="Fast smoke-train on a small subset.")
    p_train.add_argument("--epochs", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--max-train-images", type=int, default=None,
                         help="Limit number of training images (default: all).")
    p_train.set_defaults(func=cmd_train)

    p_cap = sub.add_parser("caption", help="Caption a single image.")
    p_cap.add_argument("image", help="Path to the image file.")
    p_cap.add_argument("--beam-size", type=int, default=None,
                       help="Beam size (1 = greedy).")
    p_cap.set_defaults(func=cmd_caption)

    p_eval = sub.add_parser("evaluate", help="Evaluate on the test split.")
    p_eval.add_argument("--num-images", type=int, default=200,
                        help="Number of test images to score (default: 200).")
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
