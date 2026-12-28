# Week 1 · Your first sentiment classifier

**Question:** Can simple word counts classify IMDb movie reviews reliably?

| Deliverable | Evidence |
|---|---|
| Executed notebook with loading, cleaning, vectorization and logistic regression | [Week 1 notebook](../NeuroNLP_Week1_Evaluated.ipynb) |
| Class balance and review lengths | [Class balance](../class-balance.png) · [Review-length histogram](../review-lengths.png) |
| Test accuracy and confusion matrix | [Metrics](../metrics.json) · [Confusion matrix](../confusion-matrix.png) |
| Five working prediction examples | [Student-provided examples and predictions](../personal_review_results.json) · [Earlier demonstrations](../user_examples.json) |
| Optional stop-word comparison | [Training-only experiment](verification/stopword.json) |

## Results

The IMDb source contains 50,000 reviews, 25,000 per class. Removing 424 duplicate normalized reviews leaves 49,576 unique usable examples. A stratified 80/20 split (seed 42) gives 39,660 training and 9,916 test reviews. CountVectorizer (10,000 features) is fitted exclusively on training text. Logistic regression scored **87.49% accuracy** on the archived test set, above the 85% target.

![Class balance](../class-balance.png)

![Review lengths](../review-lengths.png)

![Confusion matrix](../confusion-matrix.png)

## Run

From the repository root, install `requirements.txt` and open the notebook. Use the original IMDb CSV or the notebook's KaggleHub fallback. Restart the kernel and run all cells. The saved outputs show aggregate results; raw third-party review excerpts are inspected locally rather than published.

## Personal exercise

Shivang provided [five new reviews](../personal_reviews.csv) and their intended sentiments. A fresh fit using the hash-verified original dataset predicted all five correctly. [Recorded predictions](../personal_review_results.json) include scores and matching labels. The new refit scored 87.48% on the same held-out split; the historical 87.49% remains unchanged. Example 4 (low expectations followed by a positive conclusion) had the lowest model score of 75.5%. The personal exercise is a small sanity check, not a generalization benchmark. To test another set, place a local ignored `my_reviews.csv` in the repository root.

[Next: Week 2](README_week2.md)
