# NeuroNLP: rating and mixed-opinion experiment

Shivang Singh · SkillMe ML project · 26 December 2026

This follow-up preserves the Week 1 and Week 2 baselines. An error review found two negative movie reviews with a low numerical rating alongside positive descriptions of individual scenes. The original tokenizer removed punctuation and ignored single-digit tokens, so `3/10` and `9/10` became indistinguishable.

## Results

| Model | Correct / 9,916 | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Week 1 baseline | 8,676 | 87.49% | 87.49% |
| Week 2 NB-weighted bigram LR | 9,097 | 91.74% | 91.74% |
| Rating + local-context ensemble | 9,180 | **92.58%** | **92.58%** |

The new model corrects 190 errors and introduces 107, a net gain of 83 correct predictions (+0.84 percentage points). The follow-up corrected examples 1, 3 and 5 of the five previously reviewed mistakes. The experiment selected the final configuration using a separate 7,932-review validation set (92.55% macro F1).

| Diagnostic subset | Reviews | Week 2 | Updated |
|---|---:|---:|---:|
| Explicit ratings | 885 | 92.54% | 97.40% |
| No detected rating | 9,031 | 91.66% | 92.10% |
| Heuristic mixed-opinion subset | 1,395 | 90.18% | 92.19% |
| Mixed-opinion subset without rating | 1,224 | 90.03% | 91.58% |

[Validation](metrics/validation.json) · [Comparison](metrics/test.json) · [Full results](metrics/context_results.json)

**This IMDb result is exploratory.** Five observed test errors motivated the design. Reusing the test set means that 92.58% describes this split. Even removing those five cases afterwards cannot restore independence. The mixed-opinion subset uses a fixed text rule. IMDb supplies binary labels only.

## Method

- Preserve the original dataset, normalization and stratified 80/20 split (seed 42).
- Extract scores from raw text before punctuation removal, rescale to ten and distinguish missing, multiple and conflicting ratings. Use an increasing smooth rating feature rather than discrete competing bins.
- Fit two binary unigram/bigram logistic regression models, one using Naive Bayes log ratios and one using normalized TF-IDF.
- Score opening, closing, last sentences, words before and after the final contrast marker, and an explicit concluding phrase. Combine these scores with full-review scores and rating features using an 18-input logistic regression head.
- Train the head on four-fold out-of-fold predictions (seed 17), with vocabulary and weights fitted on each fold's training rows only. Select the combined configuration on validation macro F1 and refit on the complete training set.

## Reproduce

Download the [IMDb 50K CSV](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). Required file SHA-256:
`dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2`.

Use Python 3.12 and run the public rebuild from this directory.

```bash
python -m pip install -r requirements.txt
python train_context.py "/path/to/IMDB Dataset.csv" --jobs 2 --out fresh_run
```

The fresh run learns vocabulary again and compares to a locally refitted Week 2-style model. Tied feature frequencies can change the vocabulary cutoff and predictions, so it may not exactly match the recorded comparison. Use one worker if memory is constrained.

To compare against the archived Week 2 predictions, reconstruct the numeric reference array. Use a new output directory. The comparison can exit with a difference after saving a fresh fit if a metric deviates.

```bash
python -c "import numpy as np; np.save('reference/week2_predictions.npy', np.loadtxt('reference/week2_predictions.txt',dtype=np.int64))"
python reproduce.py "/path/to/IMDB Dataset.csv" --mode fresh --jobs 2 --out fresh_comparison
```

The exact refit uses ten archived training vocabularies, eight from folds and two from complete partitions. Replay uses trained artifacts. Both sets of files stay private. See the archived refit log and JSON for the comparison. To use `predict.py`, place a trusted local model at `models/context_sentiment.joblib`. Run the copy command only in a clean workspace.

```bash
mkdir -p models
cp -n fresh_run/context_sentiment.joblib models/context_sentiment.joblib
python predict.py "3/10" --explain
python predict.py "9/10" --explain
```

No raw reviews, private cache paths, credentials or serialized models are included. The positive score is uncalibrated.

## Leakage and reproducibility review

The audit reconstructed all four folds for both development and full training. Each document was held out exactly once in each stage that included it. No normalized text crossed a fold boundary, the development/validation boundary or the outer split. Vocabulary, document frequencies, NB ratios and classifiers are learned on fit rows. The second-level classifier sees predictions generated out of fold. Only the two combined variants compete for selection. No external rating metadata enters the features. This checks exact duplicates and the written fitting procedure. It cannot eliminate possible paraphrases or dependence introduced by studying prior mistakes.

The audit replayed the archived validation heads, final model and reference predictions. Every recorded score, slice and paired comparison matched. A separate [earlier refit log](metrics/independent_refit.txt) records the weight refit using archived vocabularies. Running a new vocabulary selection can break frequency ties differently. All five [signal tests](test_signals.py) passed.

```bash
python -m unittest -v test_signals
```

For the exact replay, run this command from the extracted private experiment folder using its own files.

```bash
python reproduce.py "/path/to/IMDB Dataset.csv" --mode replay
```

## What ratings change

A direct model call with just `3/10` or `9/10` gives the same 54.06% positive score from Week 2. Its tokenizer drops the one-digit numerator and keeps “10”. The follow-up gives 4.27% and 97.83% positive. These are isolated model probes. The app requires review text and uses Week 2.

- Explicit scores may restate the target. On 885 rated reviews, clearing only the four rating inputs of the frozen head changed 45 labels and reduced correct classifications from 862 to 837. All text features remained intact. This sensitivity check cannot isolate the effect of training a new model without ratings.
- Sixty reviews had several scores. Thirteen triggered the disagreement rule. The scaled input uses the last valid score, which can refer to an actor, another film or a fraction. The parser makes no guarantee that the final number is the overall verdict.
- The mixed-opinion rule looks for opposite-polarity words within 180 characters on either side of a contrast marker. It misses implicit contrast and can mistake negation or sarcasm for a real disagreement. On 1,224 such cases without detected ratings, accuracy rose from 90.03% to 91.58%. The change came from 26 fixes and 7 new mistakes. This measures binary accuracy on a proxy subset. It does not measure how reliably the model detects mixed sentiment.

The [artifact checks](verify_artifacts.py) use the original trusted classifiers and a fresh Week 2 run. Install the app dependencies to load the pinned tokenizer. Set the paths to private local copies. This script checks the original test predictions, all 30 leading feature weights, the vocabulary cutoff, the rating diagnostic and the length of the 300 benchmark inputs.

```bash
python verify_artifacts.py --imdb "/path/to/IMDB Dataset.csv" --classic "/path/to/original/sentiment_pipeline.joblib" --archive "/path/to/NeuroNLP_92.58" --refit "../../milestones/runs/week2" --out artifact_check.json
```

## Frozen external evaluation

The [UCI Sentiment Labelled Sentences dataset](https://doi.org/10.24432/C57604) supplies a separate product and restaurant transfer check. Both frozen models were evaluated without fitting, threshold changes or model selection. Exclude the UCI film subset. From 2,000 Amazon and Yelp sentences, remove 23 repeated normalized strings. No conflicting groups or full normalized matches to any of the original 50,000 IMDb reviews were found. The comparison includes all lengths, including 84 sentences under three words. It evaluates the models directly, outside the UI.

| Domain | N | Week 2 accuracy | Follow-up accuracy | Change in correct decisions |
|---|---:|---:|---:|---:|
| Amazon | 983 | 74.16% | 76.81% | +26 |
| Yelp | 994 | 75.35% | 79.58% | +42 |
| Pooled | 1,977 | 74.76% | 78.20% | +68 |

The follow-up fixed 149 and introduced 81 errors. The paired bootstrap 95% interval for the difference is +1.97 to +4.91 percentage points, treating retained sentences as independent. False positives fell from 405 to 282, while false negatives rose from 94 to 149. The parser found zero explicit ratings. This provides evidence about transfer of the full models to these two domains. It cannot validate the rating parser on fresh film reviews or estimate an independent IMDb accuracy.

[Raw aggregate metrics](metrics/external_uci.json) · [Evaluation script](external_eval.py) · [Audit measurements](../../milestones/verification/audit.json)

Download the original UCI ZIP and keep it private. Run from this folder with a new output file. The script checks the dataset and archived model hashes. For a separate evaluation with your own trusted refits, add `--local-refit`. Never load untrusted serialized models.

```bash
python external_eval.py --imdb "/path/to/IMDB Dataset.csv" --uci "/path/to/sentiment+labelled+sentences.zip" --classic "/path/to/original/sentiment_pipeline.joblib" --context "/path/to/NeuroNLP_92.58/models/context_sentiment.joblib" --out external_run.json
```

This separate AI-assisted experiment leaves the Week 1 and Week 2 results intact. A stronger test of ratings would use a new film-review sample with independently annotated overall verdicts and explicit score targets. Freeze the evaluation plan before inspecting errors.

## Sources

- [Maas et al., ACL 2011](https://aclanthology.org/P11-1015/) and [Wang and Manning, ACL 2012](https://aclanthology.org/P12-2018/).
- D. Kotzias (2015). [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604), UCI Machine Learning Repository, CC BY 4.0. Kotzias, Denil, de Freitas and Smyth, *From Group to Individual Labels Using Deep Features*, KDD 2015. Only aggregate statistics are distributed here.
