# Evaluation Report

Generated: 2026-12-14T05:02:38+00:00

Dataset: `data/dataset.csv` — 466 training rows, 117 test rows (stratified 80/20, seed 42).
Cross-validation: 5-fold stratified on the training split (F1).
Decision threshold: tuned on CV probabilities with FP cost=1.0, FN cost=1.5 (selected 0.326).

## Model comparison (held-out test set, tuned threshold)

| Model | Accuracy | Precision | Recall | F1 | CV F1 (mean ± std) | FP | FN | Vocab | Decision t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF unigram + Logistic Regression | 0.932 | 0.938 | 0.938 | 0.938 | 0.960 ± 0.011 | 4 | 4 | 439 | 0.490 |
| TF-IDF unigram + bigram + Logistic Regression | 0.940 | 0.938 | 0.953 | 0.946 | 0.956 ± 0.014 | 4 | 3 | 1027 | 0.434 |
| TF-IDF word unigram + char_wb (2-5) + Logistic Regression **(selected)** | 0.940 | 0.913 | 0.984 | 0.947 | 0.978 ± 0.012 | 6 | 1 | 5740 | 0.326 |

## Per-model details

### A_unigram: TF-IDF unigram + Logistic Regression

- word ngram_range: `(1, 1)`
- TF-IDF vocabulary size: 439
- Tuned decision threshold: 0.490 (CV cost 26.0)
- Training accuracy: 1.000 (for over-fitting check only, never the headline number)

Held-out metrics at the **tuned** threshold:

```text
Accuracy : 0.93
Precision: 0.94
Recall   : 0.94
F1 Score : 0.94

Confusion matrix (rows = actual, cols = predicted)
                 pred polite  pred profanity
actual polite             49               4
actual profanity           4              60

False Positives (polite flagged as profanity): 4
False Negatives (profanity missed)           : 4
```

Held-out metrics at 0.5 (reference):

```text
Accuracy : 0.94
Precision: 0.95
Recall   : 0.94
F1 Score : 0.94

Confusion matrix (rows = actual, cols = predicted)
                 pred polite  pred profanity
actual polite             50               3
actual profanity           4              60

False Positives (polite flagged as profanity): 3
False Negatives (profanity missed)           : 4
```

### B_unigram_bigram: TF-IDF unigram + bigram + Logistic Regression

- word ngram_range: `(1, 2)`
- TF-IDF vocabulary size: 1027
- Tuned decision threshold: 0.434 (CV cost 21.0)
- Training accuracy: 1.000 (for over-fitting check only, never the headline number)

Held-out metrics at the **tuned** threshold:

```text
Accuracy : 0.94
Precision: 0.94
Recall   : 0.95
F1 Score : 0.95

Confusion matrix (rows = actual, cols = predicted)
                 pred polite  pred profanity
actual polite             49               4
actual profanity           3              61

False Positives (polite flagged as profanity): 4
False Negatives (profanity missed)           : 3
```

Held-out metrics at 0.5 (reference):

```text
Accuracy : 0.93
Precision: 0.94
Recall   : 0.94
F1 Score : 0.94

Confusion matrix (rows = actual, cols = predicted)
                 pred polite  pred profanity
actual polite             49               4
actual profanity           4              60

False Positives (polite flagged as profanity): 4
False Negatives (profanity missed)           : 4
```

### C_word_char: TF-IDF word unigram + char_wb (2-5) + Logistic Regression

- word ngram_range: `(1, 1)`
- char_wb ngram: `(2, 5)`
- TF-IDF vocabulary size: 5740
- Tuned decision threshold: 0.326 (CV cost 12.5)
- Training accuracy: 1.000 (for over-fitting check only, never the headline number)

Held-out metrics at the **tuned** threshold:

```text
Accuracy : 0.94
Precision: 0.91
Recall   : 0.98
F1 Score : 0.95

Confusion matrix (rows = actual, cols = predicted)
                 pred polite  pred profanity
actual polite             47               6
actual profanity           1              63

False Positives (polite flagged as profanity): 6
False Negatives (profanity missed)           : 1
```

Held-out metrics at 0.5 (reference):

```text
Accuracy : 0.96
Precision: 0.97
Recall   : 0.95
F1 Score : 0.96

Confusion matrix (rows = actual, cols = predicted)
                 pred polite  pred profanity
actual polite             51               2
actual profanity           3              61

False Positives (polite flagged as profanity): 2
False Negatives (profanity missed)           : 3
```

## Conclusion

Selected configuration: **TF-IDF word unigram + char_wb (2-5) + Logistic Regression** (test F1 0.947, CV F1 0.978, decision threshold 0.326).

Accuracy alone is not enough for profanity detection. Watch the FP column (polite users wrongly blocked) and the FN column (profanity that slipped through) and retune `PROFANITY_FP_COST` / `PROFANITY_FN_COST` according to which error is more costly.

Inference also applies a lexicon + context allowlist on top of this pipeline.
