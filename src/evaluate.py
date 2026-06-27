"""Evaluation metrics: BLEU-1..4, ROUGE-L, and optional METEOR.

References and hypotheses are lists of *token* lists (already lowercased and stripped of
punctuation / special tokens), matching the preprocessing used for training.
"""

from __future__ import annotations

from typing import Dict, List

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu


def compute_bleu(
    references: List[List[List[str]]], hypotheses: List[List[str]]
) -> Dict[str, float]:
    """Corpus BLEU-1..4 with smoothing.

    references[i]: list of reference token-lists for hypothesis i.
    hypotheses[i]: predicted token-list for sample i.
    """
    smooth = SmoothingFunction().method1
    weights = {
        "BLEU-1": (1.0, 0, 0, 0),
        "BLEU-2": (0.5, 0.5, 0, 0),
        "BLEU-3": (1 / 3, 1 / 3, 1 / 3, 0),
        "BLEU-4": (0.25, 0.25, 0.25, 0.25),
    }
    scores: Dict[str, float] = {}
    for name, w in weights.items():
        scores[name] = corpus_bleu(
            references, hypotheses, weights=w, smoothing_function=smooth
        )
    return scores


def compute_rouge_l(
    references: List[List[List[str]]], hypotheses: List[List[str]]
) -> float:
    """Average ROUGE-L F-measure, taking the best reference per hypothesis."""
    try:
        from rouge_score import rouge_scorer
    except Exception:
        return float("nan")

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    total = 0.0
    for refs, hyp in zip(references, hypotheses):
        hyp_str = " ".join(hyp)
        best = 0.0
        for ref in refs:
            ref_str = " ".join(ref)
            score = scorer.score(ref_str, hyp_str)["rougeL"].fmeasure
            best = max(best, score)
        total += best
    return total / max(len(hypotheses), 1)


def compute_meteor(
    references: List[List[List[str]]], hypotheses: List[List[str]]
) -> float:
    """Average METEOR over the corpus. Returns NaN if NLTK data is unavailable."""
    try:
        from nltk.translate.meteor_score import meteor_score

        # Ensure required corpora exist.
        import nltk

        try:
            nltk.data.find("corpora/wordnet.zip")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)

        total = 0.0
        for refs, hyp in zip(references, hypotheses):
            total += meteor_score(refs, hyp)
        return total / max(len(hypotheses), 1)
    except Exception:
        return float("nan")


def evaluate_all(
    references: List[List[List[str]]],
    hypotheses: List[List[str]],
    include_meteor: bool = True,
) -> Dict[str, float]:
    """Compute all metrics and return them in a single dict."""
    scores = compute_bleu(references, hypotheses)
    scores["ROUGE-L"] = compute_rouge_l(references, hypotheses)
    if include_meteor:
        scores["METEOR"] = compute_meteor(references, hypotheses)
    return scores
