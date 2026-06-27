# FINAL_REPORT_TEMPLATE.md

> Template for the final project report. Replace the bracketed placeholders with final
> results once training and evaluation are complete.

# The Visual Storyteller — Image Captioning Final Report

## 1. Project Overview

[One paragraph: the task (image captioning), the dataset (Flickr8k), and the approach
(Show, Attend and Tell). State the goal and high-level outcome.]

## 2. Architecture

[Describe the encoder (ResNet-50), attention (Bahdanau soft attention), and decoder
(LSTM). Include the architecture diagram from ARCHITECTURE.md. Note key dimensions:
embed=256, attention=512, decoder=512.]

```mermaid
graph TD
  Image --> Encoder --> Features --> Attention --> Decoder --> Caption
```

## 3. Dataset

- Source: Flickr8k (`caption_data/`).
- Size: 8,091 images, ~40,455 captions (5 per image).
- Splits (by image): train [N], validation [N], test [N].
- Vocabulary size: [V] (min word frequency = [f]).
- Preprocessing summary: [lowercasing, punctuation removal, special tokens, transforms].

## 4. Results

| Metric | Validation | Test |
|--------|-----------|------|
| BLEU-1 | [ ] | [ ] |
| BLEU-2 | [ ] | [ ] |
| BLEU-3 | [ ] | [ ] |
| BLEU-4 | [ ] | [ ] |
| ROUGE-L | [ ] | [ ] |
| METEOR | [ ] | [ ] |

- Training configuration: [epochs, batch size, optimizer, learning rate, hardware].
- Training time: [hh:mm], best epoch: [n].
- Loss curve: [insert plot / reference to notebook output].

## 5. Evaluation

[Summarize quantitative results and how they were computed (beam size, references).
Compare greedy vs beam search if relevant.]

### Qualitative Examples

[Insert 4-8 test images with generated captions; include attention visualizations.]

## 6. Discussion

[Interpret the results. What does the model do well? How do attention maps align with the
generated words? How do BLEU/ROUGE/METEOR compare to expectations for Flickr8k?]

## 7. Limitations

- [e.g., small dataset, generic captions, miscounting, hallucinations.]
- [Hardware constraints limited batch size / encoder fine-tuning.]
- [Metric limitations: BLEU does not capture semantic adequacy fully.]

## 8. Future Work

- [Transformer decoder; encoder fine-tuning; CIDEr/SPICE metrics.]
- [Larger datasets (Flickr30k, COCO); RL-based caption optimization.]
- [Better decoding: length-normalized / diverse beam search.]

## 9. Reproducibility & How to Run

[Point to README.md: environment setup, training command, inference usage. Note seed and
artifact locations (`outputs/best_model.pth`, `outputs/vocab.pkl`).]

## 10. Contributions (for group submissions)

[List each member and their contributions, reflected in the Git history.]
