# NeuroNLP · Sentiment Studio

Shivang Singh · SkillMe Machine Learning

How does a classifier handle a review that praises the acting and gives the film 3/10? NeuroNLP starts with word counts, tests word pairs, and puts the selected classifier next to DistilBERT in a Streamlit app. A separate experiment studies ratings and mixed opinions.

[Open the live NeuroNLP app](https://neuronlp-shivang.streamlit.app/) · [Watch the 49.64-second recorded demo](milestones/evidence/NeuroNLP_Demo.mp4) · [Run the app](milestones/APP_README.md) · [Check the numbers](milestones/verification/audit.json)

## Four-week submission index

| Week | Milestone | Deliverables and evidence |
|---|---|---|
| 1 | First sentiment classifier | [Week 1 report](milestones/README_week1.md) · [Notebook](NeuroNLP_Week1_Evaluated.ipynb) · [Charts and metrics](metrics.json) |
| 2 | Better features and honest evaluation | [Week 2 report](milestones/README_week2.md) · [Notebook](milestones/NeuroNLP_Week2_Report.ipynb) · [Saved model](milestones/sentiment_pipeline.joblib) |
| 3 | Sentiment Analyzer web app | [Week 3 report](milestones/README_week3.md) · [Live app](https://neuronlp-shivang.streamlit.app/) · [Week 3 demo](milestones/evidence/NeuroNLP_Week3_Demo.mp4) |
| 4 | Compare with a pretrained transformer | [Week 4 report](milestones/README_week4.md) · [Comparison notebook](milestones/NeuroNLP_Week4_Comparison.ipynb) · [Capstone demo](milestones/evidence/NeuroNLP_Demo.mp4) |

[Rubric checklist](milestones/SKILLME_CHECKLIST.md) · [Full recorded test evidence](milestones/verification/audit.json)

![Single-review prediction with the strongest positive and negative contributions](milestones/evidence/NeuroNLP_Single.png)

## Recorded results

| Experiment | Evaluation | Correct | Accuracy | Macro F1 |
|---|---|---:|---:|---:|
| [Week 1 word counts](NeuroNLP_Week1_Evaluated.ipynb) | IMDb test | 8,676 / 9,916 | 87.49% | 87.49% |
| [Week 2 NB-weighted logistic regression](milestones/README_week2.md) | Same test | 9,097 / 9,916 | 91.74% | 91.74% |
| [Rating and context follow-up](experiments/rating-context/README.md) | Reused IMDb test, exploratory | 9,180 / 9,916 | 92.58% | 92.58% |
| [Week 4 classical model](milestones/APP_README.md) | Fixed test subset | 267 / 300 | 89.00% | 88.98% |
| [Week 4 DistilBERT SST-2](milestones/APP_README.md) | Same 300 | 256 / 300 | 85.33% | 85.32% |

The app uses the Week 2 classifier. Reviewing five test errors inspired the follow-up. The 92.58% is descriptive because those test cases helped shape the design. On a separate [UCI Amazon and Yelp transfer test](experiments/rating-context/metrics/external_uci.json), the frozen Week 2 and follow-up models scored 74.76% and 78.20% on 1,977 sentences. These short product and restaurant comments measure a different task.

## Data and baseline

The [Kaggle IMDb 50K CSV](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) has 25,000 reviews per label, zero missing review or sentiment values and 418 repeated raw reviews. Normalizing and removing 424 duplicate rows leaves 49,576. No normalized review appears on both sides of the split. This check does not rule out near duplicates or reviews of the same film.

1. Inspect three reviews locally. Plot class counts and word lengths.
2. Lowercase, replace HTML break tags and ASCII punctuation with spaces, then collapse whitespace. Ten rows matched a broader tag-like pattern. The notebook includes a separate HTML parser check that leaves the historical pipeline intact.
3. Encode negative as 0 and positive as 1. Use a stratified 80/20 split with seed 42. This gives 39,660 training reviews and 9,916 test reviews. The randomized split differs from the [Stanford benchmark](https://ai.stanford.edu/~amaas/data/sentiment/).
4. Fit [CountVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html) with 10,000 features on training text. Transform test text with the same vocabulary. Fit [logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) with 1,000 maximum iterations and seed 42.
5. Inspect the [baseline metrics](metrics.json). The model misclassified 641 negative and 599 positive reviews. Bag-of-words loses word order and can miss negation.

The [five demonstrations](user_examples.json) were prepared with AI assistance at Shivang’s request. All five matched the intended labels in the archived run. The negative score on “This movie was not good at all” was only 53.51%. The examples are a sanity check. They do not establish independent authorship or estimate performance on new reviews.

![Class balance](class-balance.png)
![Review lengths](review-lengths.png)
![Week 1 confusion matrix](confusion-matrix.png)

### Student-provided review exercise

Shivang provided five new reviews with intended sentiments. A fresh refit of the original Week 1 pipeline classified all five correctly; its independent test accuracy was 87.48% (8,675/9,916). The weakest of the five scores was 75.5% for the review that first expected a disaster but ultimately enjoyed the film. See [the exact five reviews](personal_reviews.csv) and [actual predictions](personal_review_results.json). These examples are not a new test-set accuracy estimate.

## Reproduce

Use Python 3.12 in a virtual environment. From the repository root, run the following command.

```bash
python -m pip install -r requirements.txt
```

Open the [Week 1 notebook](NeuroNLP_Week1_Evaluated.ipynb) in Jupyter or [Google Colab](https://colab.research.google.com/). Use a CPU runtime. Place the original `IMDB Dataset.csv` beside it or use the KaggleHub fallback. Restart the kernel and run all cells in order. The personal exercise reads the supplied `personal_reviews.csv`; to test five different reviews, create an ignored `my_reviews.csv` with the same columns. Keep raw IMDb outputs private when saving a rerun.

The audit used a local CSV and separate fresh IPython kernels. Week 1 retraining got 8,677 correct (87.51%), one more than the archived run. The precise reason for the difference is unresolved. An independent Week 2 fit got 9,094 correct (91.71%). The archived classifier reproduced **all 9,916** Week 2 predictions. See [why fresh fits can differ](milestones/README_week2.md).

- [Week 2 training and model selection](milestones/README_week2.md) includes a [report notebook](milestones/NeuroNLP_Week2_Report.ipynb), classification report, error review and charts.
- [Weeks 3 and 4](milestones/APP_README.md) cover local setup, clickable examples, a batch download, screenshots, transformer comparison, timing and tests.
- [Rating and context](experiments/rating-context/README.md) documents the separate experiment, validation and transfer protocols, limitations and replay options.

The code, demonstrations, testing, documentation and automated recording were AI-assisted. Personal reflections belong to the student. The archived Week 2 trained pipeline is included for the public Streamlit app; no raw dataset, private error files or account details are included. The rating-context experiment remains separate.

## Sources

[Maas et al., ACL 2011](https://aclanthology.org/P11-1015/) · [Wang and Manning, ACL 2012](https://aclanthology.org/P12-2018/) · [SkillMe Machine Learning](https://www.skill-me-intern.in/internships/machine-learning)
