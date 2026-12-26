"""Word models. All vocabulary, NB and IDF estimates belong to the fit rows."""
from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from neuronlp_data import clean_text
from nb_weights import NBLogRatio

def folds(y):
    return StratifiedKFold(n_splits=4, shuffle=True, random_state=17).split(np.zeros(len(y)), y)

@dataclass
class ReviewScorer:
    vectorizer: CountVectorizer
    weights: np.ndarray
    intercept: float
    idf: object = None
    normalized_weights: object = None
    normalized_intercept: float = 0.

    def score(self, x):
        return np.asarray(x @ self.weights).ravel() + self.intercept

    def normalized_score(self, x):
        return np.asarray(self.idf.transform(x) @ self.normalized_weights).ravel() + self.normalized_intercept

@threadpool_limits.wrap(limits=1, user_api="blas")
def fit_scorer(texts, y, normalized=True):
    vec = CountVectorizer(preprocessor=clean_text, ngram_range=(1, 2), binary=True,
                          min_df=2, max_features=200_000)
    x = vec.fit_transform(texts)
    nb = NBLogRatio().fit(x, y)
    clf = LogisticRegression(C=1., max_iter=1000, random_state=42).fit(nb.transform(x), y)
    result = ReviewScorer(vec, nb.r_ * clf.coef_[0], float(clf.intercept_[0]))
    if normalized:
        result.idf = TfidfTransformer()
        alternative = LogisticRegression(C=10., max_iter=1000, random_state=42)
        alternative.fit(result.idf.fit_transform(x), y)
        result.normalized_weights = alternative.coef_[0]
        result.normalized_intercept = float(alternative.intercept_[0])
    return result
