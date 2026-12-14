# Evaluation Report

Generated: 2026-09-11T06:44:25+00:00

Dataset: `data/dataset.csv` — 442 training rows, 111 test rows (stratified 80/20, seed 42).
Cross-validation: 5-fold stratified on the training split (F1).

## Model comparison (held-out test set)

| Model | Accuracy | Precision | Recall | F1 | CV F1 (mean ± std) | FP | FN | Vocab |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF unigram + Logistic Regression **(selected)** | 0.973 | 0.983 | 0.966 | 0.974 | 0.945 ± 0.021 | 1 | 2 | 426 |
| TF-IDF unigram + bigram + Logistic Regression | 0.964 | 0.966 | 0.966 | 0.966 | 0.945 ± 0.021 | 2 | 2 | 980 |

## Per-model details

### A_unigram: TF-IDF unigram + Logistic Regression

- ngram_range: `(1, 1)`
- TF-IDF vocabulary size: 426
- Training accuracy: 1.000 (for over-fitting check only, never the headline number)

```text
Accuracy : 0.97
Precision: 0.98
Recall   : 0.97
F1 Score : 0.97

Confusion matrix (rows = actual, cols = predicted)
                 pred polite  pred profanity
actual polite             51               1
actual profanity           2              57

False Positives (polite flagged as profanity): 1
False Negatives (profanity missed)           : 2
```

### B_unigram_bigram: TF-IDF unigram + bigram + Logistic Regression

- ngram_range: `(1, 2)`
- TF-IDF vocabulary size: 980
- Training accuracy: 1.000 (for over-fitting check only, never the headline number)

```text
Accuracy : 0.96
Precision: 0.97
Recall   : 0.97
F1 Score : 0.97

Confusion matrix (rows = actual, cols = predicted)
                 pred polite  pred profanity
actual polite             50               2
actual profanity           2              57

False Positives (polite flagged as profanity): 2
False Negatives (profanity missed)           : 2
```

## Conclusion

Selected configuration: **TF-IDF unigram + Logistic Regression** (test F1 0.974, CV F1 0.945).

Accuracy alone is not enough for profanity detection. Watch the FP column (polite users wrongly blocked) and the FN column (profanity that slipped through) and choose the confidence threshold according to which error is more costly.
