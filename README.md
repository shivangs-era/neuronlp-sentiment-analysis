# NeuroNLP | IMDB Sentiment Classifier

**SkillMe Machine Learning track · NeuroNLP project**

A binary sentiment classification project for movie reviews, progressing from a word-count baseline to weighted word pairs, an interactive Streamlit application, a transformer comparison, and a separate rating-aware experiment.

## Results at a glance

| Stage | Accuracy on the same 9,916-review split |
| --- | ---: |
| Week 1: word-count baseline | 87.49% |
| Week 2: NB-weighted unigram/bigram logistic regression | 91.74% |
| Follow-up: rating and local-context model | **92.58% (exploratory)** |

The follow-up was driven by previously examined errors, so its test result is not a fresh independent benchmark. The original milestones remain unchanged.

## Dataset

- [IMDB Dataset of 50K Movie Reviews (Kaggle)](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- 50,000 reviews: 25,000 positive and 25,000 negative; no missing review or label values.
- 418 exact duplicate raw reviews were detected. After cleaning and removing duplicate normalized text, 49,576 usable reviews remained.
- A stratified 80/20 split (`random_state=42`) yielded 39,660 training reviews and 9,916 test reviews. This randomized split differs from the original benchmark's predefined split.

## Approach

1. Inspect label balance and review length distribution.
2. Lowercase text, remove HTML line breaks and replace punctuation with spaces; normalize whitespace.
3. Map positive labels to 1 and negative labels to 0. Remove duplicate normalized text before splitting to avoid identical text across train and test.
4. Fit `CountVectorizer(max_features=10000)` on training text only, then transform held-out test text.
5. Train `LogisticRegression(max_iter=1000, random_state=42)` and evaluate on the untouched test partition.

## Results

| Metric | Value |
| --- | ---: |
| Held-out accuracy | 87.49% |
| Correct predictions | 8,676 / 9,916 |
| Incorrect predictions | 1,240 |
| Macro F1 | 0.8749 |
| Positive recall | 87.96% |
| Negative recall | 87.02% |

![Confusion matrix](confusion-matrix.png)

![Label balance](class-balance.png)

![Review length distribution](review-lengths.png)

The five review sentences supplied by Shivang (drafted with AI assistance) were all classified correctly. The sentence “This movie was not good at all” was classified as negative with a model probability of 0.5351 for the negative label, close to the decision boundary. These five examples are a sanity check, not a representative accuracy estimate.

## Reproduce

1. Open `NeuroNLP_Week1_Evaluated.ipynb` in [Google Colab](https://colab.research.google.com/) or a local Jupyter runtime.
2. Use a CPU runtime. Install `requirements.txt` if working locally.
3. Allow the notebook to download the public Kaggle dataset with KaggleHub, or download `IMDB Dataset.csv` from the dataset page and place it in the notebook's working directory.
4. Restart the kernel and run all cells in order. The notebook records the observed package versions and actual results; slightly different library versions may change results.
5. Inspect the three review examples locally. The saved notebook omits full third-party review excerpts from its outputs. Do not redistribute the raw dataset or share credentials.

Recorded baseline environment: pandas 2.2.3 and scikit-learn 1.8.0. The notebook documents its development and evaluation provenance.

## Limitations and next steps

Bag-of-words features count terms but do not preserve full ordering and context. The near-boundary negation example is a useful case for investigating word bigrams. Week 2 will compare feature representations using training/validation data, keeping the test partition separate from tuning. The reported 87.49% is the baseline for this specific split, not a directly comparable official IMDB benchmark score.

## References

- Maas, A. L. et al. (2011). [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/). ACL.
- [Original project and dataset details](https://ai.stanford.edu/~amaas/data/sentiment/)
- [scikit-learn CountVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html)
- [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [SkillMe Machine Learning program](https://www.skill-me-intern.in/internships/machine-learning)


## Weeks 2–4: expanded NeuroNLP project

The next project milestones are available as a tested, AI-assisted development/reference implementation, pending personal review and program approval.

- [Week 2 evaluation](milestones/README_week2.md): four classical variants, fixed 9,916-review held-out test, validation-selected NB-weighted bigram logistic regression **91.74% accuracy** and macro F1 **91.74%**. See [report notebook](milestones/NeuroNLP_Week2_Report.ipynb) and [comparison chart](milestones/charts/week2-comparison.svg).
- [Week 3 app and Week 4 comparison](milestones/APP_README.md): Streamlit single-review and CSV modes, model feature evidence, two-model comparison, six automated tests passed and 20 real CSV rows tested. The fixed 300-review capstone compares classical NB-weighted LR (89.00%, 2.20 ms/review) against DistilBERT SST-2 (85.33%, 608.91 ms/review) in this CPU run. See [benchmark chart](milestones/charts/week4-comparison.svg).
- [Reproduce training](milestones/week2_repro.py), [app code](milestones/app.py), [capstone benchmark](milestones/week4.py), [tests](milestones/test_app.py). Generate the trained model locally; raw dataset text, serialized model weights and credentials are not committed. A live demo recording and milestone review are still pending.

## Follow-up: rating and mixed-opinion experiment

[Experiment code, evaluation and reproduction instructions](experiments/rating-context/README.md). The original cleaner made `3/10` and `9/10` indistinguishable to the tokenizer. The follow-up preserves explicit ratings and learns to combine evidence from full reviews, contrast phrases and conclusions. It recorded **92.58%** accuracy (9,180/9,916), compared with 91.74% (9,097/9,916) for the saved Week 2 model. It fixed 190 errors and introduced 107, a net gain of 83 correct predictions; three of five previously reviewed errors were corrected. Validation macro F1 was 92.55%. A second refit from archived training vocabularies reproduced every recorded metric, and all five preprocessing regression tests passed. This is an exploratory follow-up on the same previously examined test split, not an independent generalization claim or a replacement for the milestone model. The next step is evaluation on fresh unseen data.
