# NeuroNLP — Week 2: better features and evaluation

Development and evaluation reference prepared with AI assistance; Shivang provided the project direction and original Week 1 test sentences. The five new mistakes need Shivang's own review before milestone submission.

## Results

Week 1 accuracy: **87.49%**. Four model variants use the same fixed split (39,660 training reviews; 9,916 held-out reviews). A stratified 7,932-review validation subset of the training partition was used to select the final model by macro F1. Then all variants were refit on the full training partition and the held-out split was scored. No held-out labels were used to choose the winning model.

| Model | Validation macro F1 | Held-out accuracy | Held-out macro F1 |
|---|---:|---:|---:|
| Unigram LR | 89.77% | 90.07% | 90.07% |
| Bigram LR | 91.30% | 91.50% | 91.50% |
| Bigram NB | 88.50% | 89.42% | 89.42% |
| NB-weighted bigram LR (selected on validation) | 91.60% | 91.74% | 91.74% |

The validation-selected model is **NB-weighted bigram LR**, with **91.74%** held-out accuracy, a 4.25 percentage-point improvement. The strongest required TF-IDF/Naive Bayes variation by validation is Bigram LR.

![Model comparison](charts/week2-comparison.svg)
![Confusion matrix](charts/week2-confusion.svg)
![Feature weights](charts/week2-weights.svg)

## Method

- Use the same 49,576 unique normalized IMDb observations and seed-42 split as Week 1. Vocabulary and class weights are learned only from training text.
- Compare TF-IDF unigrams, unigram+bigrams, multinomial Naive Bayes, plus a research-inspired binary unigram+bigram representation with smoothed class log ratios and logistic regression. This last method is inspired by NB-SVM but is **not an exact replication**; it uses logistic regression for probability outputs.
- A bigram captures two consecutive words, such as `not good`. The NB feature weighting provides greater weight to patterns that differ between positive and negative training reviews. The signed effective coefficient reflects both the learned classifier weight and, for the NB-weighted candidate, the training-only log ratio.
- Precision asks how often predictions of a class are correct. Recall asks how many true reviews of that class are identified. Macro F1 averages the class-level harmonic means without favoring either class.
- Five actual mistakes are selected deterministically for private review. Raw IMDb review text is not bundled with public artifacts. The model may struggle with sarcasm, mixed sentiment, slang, and text outside its training domain; verify on examples rather than assuming these are the observed errors.

## Run

1. Download the 50,000-review CSV from [Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews). Do not commit the dataset or raw review excerpts.
2. Install Python requirements. Run `python week2_repro.py '/path/to/IMDB Dataset.csv'` (CPU). This performs all model comparisons and writes metrics, charts, local model files and private error samples. For a fresh run start in an empty results workspace or remove only your own generated checkpoint files. Interrupted runs can resume from checkpoints in the same configuration.
3. The saved `sentiment_pipeline.joblib` includes the tokenizer/vectorizer and classifier; `tfidf_pipeline.joblib` keeps the best required TF-IDF model. Only load your own generated model or a verified trusted artifact. This project does not claim calibrated confidence or production medical/political inference.

## References

- Maas et al. (2011), [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/). Our randomized deduplicated split differs from the official benchmark split.
- Wang & Manning (2012), [Baselines and Bigrams](https://aclanthology.org/P12-2018/). Paper motivates bigrams and NB feature weighting; our implementation is a logistic variant and our split differs.
- Zhang & Arefyev (2022), [The Document Vectors Using Cosine Similarity Revisited](https://aclanthology.org/2022.insights-1.17/). Motivates careful alignment and evaluation rather than optimizing against the test set.

## Preliminary error review (AI-assisted analysis; personal observation pending)

The five randomly sampled mistakes were all negative-to-positive errors. Several mixed critical statements with praise: positive descriptions of individual scenes, sound, performances or atmosphere appeared alongside a negative overall judgment. One positive-sounding review carries a negative dataset label, which also illustrates possible label ambiguity. This tiny sample is not a systematic study of every failure type. Review IDs and raw review text stay local. Shivang will add his own interpretation after reviewing the examples.
