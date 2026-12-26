# Week 2 · What changed when the model saw word pairs?

The comparison uses the Week 1 split. Split the 39,660 training rows again with stratification and seed 7. Fit on 31,728 development examples and select by macro F1 on 7,932 validation examples. Refit all four variants on the full training partition for reporting. The held-out scores are separate from selection.

## Archived results

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| TF-IDF unigram LR | 89.77% | 90.07% | 90.07% |
| TF-IDF unigram + bigram LR | 91.30% | 91.50% | 91.50% |
| TF-IDF unigram + bigram Multinomial NB | 88.50% | 89.42% | 89.42% |
| Binary counts + NB ratios + LR | **91.60%** | **91.74%** | **91.74%** |

[Report notebook](NeuroNLP_Week2_Report.ipynb) · [Full recorded metrics](week2_metrics.json) · [Training script](week2_repro.py)

The best required TF-IDF variant uses bigrams and logistic regression. The additional NB-weighted variant won on validation and gained 421 correct decisions over Week 1. A bigram represents adjacent words such as “not good”. The extra model uses binary presence, learns a smoothed log ratio of positive-to-negative feature frequencies and fits logistic regression on those weighted features. The feature vocabulary, IDF and class ratios are fit within the relevant training data. The classifier is a logistic variant inspired by [Wang and Manning, 2012](https://aclanthology.org/P12-2018/).

![Shared-split comparison](charts/week2-comparison.svg)
![Confusion matrix, negative first](charts/week2-confusion.svg)
![Fifteen strongest positive and fifteen strongest negative effective weights](charts/week2-weights.svg)

The archived matrix contains 4,492 true negatives, 447 false positives, 372 false negatives and 4,605 true positives. Positive precision is 91.15% and recall is 92.53%. Precision asks how often a positive prediction was right. Recall asks how many true positives were caught. Macro F1 averages the two class F1 scores. The 30 displayed effective feature weights were checked against the saved pipeline.

## Rebuild on CPU

Run from `milestones/` in a Python 3.12 environment. Obtain the [IMDb CSV](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and preserve its original bytes and row order. Its SHA-256 is `dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2`.

```bash
python -m pip install -r requirements-training.txt
python week2_repro.py "/path/to/IMDB Dataset.csv" --out runs/week2
```

Each run requires a new directory. This prevents loading stale results or overwriting the archived metrics. The script saves the selected pipeline and best TF-IDF pipeline, raw-text reload checks, JSON metrics and three SVG charts. Open the new copy of `NeuroNLP_Week2_Report.ipynb` inside the run folder and execute all cells. The notebook reads those files. Training occurs in Python.

The fresh audit fit selected the same model and scored 9,094/9,916 (91.71%). Each 200,000-term vocabulary included 8,099 features absent from the other. Every differing feature occurred in exactly five training documents. Ties at the feature cutoff make an exact match uncertain across runs. Forty-one decisions differed. The original trusted pipeline matched all 9,916 archived predictions. Keep fresh outputs separate.

## Five errors for personal review

The same five archived errors can be recovered privately, even if the fresh model makes different mistakes.

```bash
python review_errors.py "/path/to/IMDB Dataset.csv"
```

Read `private/week2-errors.txt` locally. The helper checks the CSV and recorded confusion matrix before sampling five errors with seed 42 and refuses to replace an existing review file. The refit’s own five examples are in its separate private folder. Never commit either file.

The initial AI-assisted review found five negative labels predicted positive. Praise for particular scenes or performances can outweigh the overall verdict in a word-based model. Two examples contained a 3/10 score. Another strongly praised a performance, which makes the dataset label worth questioning. This small sample cannot establish how common these patterns are. Personal interpretation remains with the student.

## Optional training-only checks

```bash
python extensions.py "/path/to/IMDB Dataset.csv" grid --out runs/grid.json
python extensions.py "/path/to/IMDB Dataset.csv" stopword --out runs/stopword.json
```

[GridSearchCV](verification/grid.json) tested four combinations of logistic C (1 or 10) and TF-IDF min_df (2 or 5) in three shuffled, stratified training folds. C=10 and min_df=2 won with 90.72% mean CV macro F1. Validation macro F1 was 91.43% for this fresh TF-IDF fit. This confirmed the existing settings. [Stopword removal](verification/stopword.json) reduced count-model validation accuracy from 87.14% to 86.60%. Neither check selected or replaced the milestone model.

[Dataset paper](https://aclanthology.org/P11-1015/) · [Application and capstone](APP_README.md)
