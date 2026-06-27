# EVALUATION_PLAN.md

## 1. Goals

Measure how faithful and fluent generated captions are, using standard automatic metrics
plus qualitative inspection. Each test image has up to 5 human reference captions, which
are used as the references for all metrics.

## 2. BLEU Metrics

- **BLEU-1..4** via NLTK `corpus_bleu` with smoothing (`SmoothingFunction().method1`).
- BLEU measures n-gram precision between the generated caption and the reference set.
- **BLEU-4** is the primary model-selection and reporting metric (standard for captioning).
- Reported on the validation split during training (model selection) and on the held-out
  test split for final numbers.

## 3. ROUGE

- **ROUGE-L** via the `rouge-score` package, computed against the best-matching reference
  (or averaged over references). Captures longest-common-subsequence overlap and recall.

## 4. METEOR (Optional)

- NLTK `meteor_score` against the reference set. METEOR accounts for synonymy and
  stemming, often correlating better with human judgment than BLEU. Reported when the
  required NLTK data (`wordnet`, `omw-1.4`) is available.

## 5. Evaluation Procedure

```mermaid
flowchart TD
  test["Test split images"] --> gen["generate_caption (beam or greedy)"]
  gen --> hyp["Hypotheses"]
  refs["5 references per image"] --> score
  hyp --> score["Compute BLEU-1..4, ROUGE-L, METEOR"]
  score --> report["Aggregate corpus-level scores"]
```

- Tokenization is consistent between hypotheses and references (lowercase, punctuation
  stripped, special tokens removed).
- Beam search (size ~3-5) for the final reported metrics; greedy for quick checks.

## 6. Qualitative Examples

- Show a grid of test images with their generated captions.
- Overlay attention heatmaps per generated word to illustrate grounding.
- Include a mix of common scenes (people, dogs, sports) representative of Flickr8k.

## 7. Error Analysis

Categorize failures, for example:
- **Hallucination:** mentions objects not present.
- **Miscount:** wrong number of objects ("two dogs" vs one).
- **Attribute errors:** wrong color/clothing/action.
- **Repetition / truncation:** repeated phrases or captions cut short.
- **Generic captions:** safe but uninformative ("a man is doing a trick").

## 8. Failure Cases

Deliberately surface and discuss:
- Unusual or cluttered scenes.
- Rare objects underrepresented in training.
- Images visually dissimilar to the training distribution.

For each, present the image, the generated caption, and a short note on the likely cause
(data sparsity, attention drift, vocabulary gaps).

## 9. Reporting

Final metrics are summarized in a table (BLEU-1..4, ROUGE-L, METEOR) on the test split,
alongside example outputs, in `FINAL_REPORT_TEMPLATE.md` and the inference notebook.
