# NeuroNLP: rating and mixed-opinion experiment

Shivang Singh · SkillMe ML project · 26 December 2026

This follow-up preserves the Week 1 and Week 2 baselines. The motivation was an error analysis: two negative movie reviews contained a low numerical rating alongside positive descriptions of individual scenes. The original tokenizer removed punctuation and ignored single-digit tokens, so `3/10` and `9/10` became indistinguishable.

## Results

| Model | Correct / 9,916 | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Week 1 baseline | 8,676 | 87.49% | 87.49% |
| Week 2 NB-weighted bigram LR | 9,097 | 91.74% | 91.74% |
| Rating + local-context ensemble | 9,180 | **92.58%** | **92.58%** |

The new model corrects 190 errors and introduces 107, a net gain of 83 correct predictions (+0.84 percentage points). Three of the five previously reviewed mistakes are corrected. The experiment selected the final configuration using a separate 7,932-review validation set (92.55% macro F1).

| Diagnostic subset | Reviews | Week 2 | Updated |
|---|---:|---:|---:|
| Explicit ratings | 885 | 92.54% | 97.40% |
| No detected rating | 9,031 | 91.66% | 92.10% |
| Heuristic mixed-language subset | 1,395 | 90.18% | 92.19% |
| Mixed-language subset without rating | 1,224 | 90.03% | 91.58% |

Results and detailed confusion matrices: [validation](metrics/validation.json), [comparison](metrics/test.json), [full results](metrics/context_results.json).

**Important:** This is exploratory evaluation on the previously examined IMDb test split. Five of its errors motivated this change. The test results are descriptive, not a fresh independent generalization estimate. The mixed-language subset is a fixed heuristic, not an annotated mixed-sentiment class. Ratings can make the overall label easier to infer. No review labels were changed.

## Method

- Preserve the original dataset, normalization and stratified 80/20 split (seed 42).
- Extract scores from raw text before punctuation removal, rescale to ten and distinguish missing, multiple and conflicting ratings. Use an increasing smooth rating feature rather than discrete competing bins.
- Fit two binary unigram/bigram logistic regression models, one using Naive Bayes log ratios and one using normalized TF-IDF.
- Score opening, closing, last sentences, words before and after the final contrast marker, and an explicit concluding phrase. Combine these scores with full-review scores and rating features using an 18-input logistic regression head.
- Train the head on four-fold out-of-fold predictions (seed 17), with vocabulary and weights fitted on each fold's training rows only. Select the combined configuration on validation macro F1 and refit on the complete training set.

## Reproduce

Download the [IMDb 50K CSV](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). Required file SHA-256:
`dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2`.

Use Python 3.12 and the pinned requirements. Public source supports a complete independent rebuild:

```bash
python -m pip install -r requirements.txt
python train_context.py "/path/to/IMDB Dataset.csv" --jobs 2 --out fresh_run
```

The fresh run learns vocabulary again and compares to a locally refitted Week 2-style model. Tied feature frequencies can change the vocabulary cutoff and predictions, so it may not exactly match the recorded comparison. Use one worker if memory is constrained.

For a comparison against the archived Week 2 prediction vector instead of the local refit, reconstruct the numeric reference array (no review text or IDs are stored):

```bash
python -c "import numpy as np; np.save('reference/week2_predictions.npy', np.loadtxt('reference/week2_predictions.txt',dtype=np.int64))"
python reproduce.py "/path/to/IMDB Dataset.csv" --mode fresh --jobs 2 --out fresh_comparison
```

The exact replay/refit uses ten fold-specific vocabulary lists or trained artifacts kept in the private original experiment archive. These corpus-derived vocabularies and serialized models are not published. The archived refit log is included as provenance; its full comparison is captured in the JSON files. The public `predict.py` expects a locally generated trusted model at `models/context_sentiment.joblib`. Copy your local trained output there to use it:

```bash
mkdir -p models
cp fresh_run/context_sentiment.joblib models/context_sentiment.joblib
python predict.py "3/10" --explain
python predict.py "9/10" --explain
```

No raw reviews, private cache paths, credentials or serialized models are included. The positive score is uncalibrated.

## Limitations and future work

Unconventional ratings, fractions, sarcasm, contradictory ratings and ambiguous labels can still mislead the classifier. Explicit ratings may describe an individual actor rather than the overall film. The next generalization check should use a new, independently sourced or held-back dataset.

This is a separate AI-assisted development experiment, based on the user's direction and the earlier project results; it does not replace the documented Week 2 milestone or imply program approval.

References: [Maas et al. (2011)](https://aclanthology.org/P11-1015/), [Wang and Manning (2012)](https://aclanthology.org/P12-2018/).

## Independent reproduction check

A second CPU refit from the exact archived training vocabularies, without loading the archived model binaries, reproduced all recorded validation/test metrics, diagnostic slices and paired comparisons. See [independent refit log](metrics/independent_refit.txt). Five regression tests check raw rating extraction, normalization, invalid dates and ratings, monotonic score features, and contrast/conclusion extraction:

```bash
python -m unittest -v test_signals.py
```

This verifies reproducibility of the reused test-split experiment, not performance on a newly held-out dataset.
