"""Training-only smoothed Naive Bayes feature ratios, inspired by Wang & Manning (2012)."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class NBLogRatio(BaseEstimator, TransformerMixin):
    def __init__(self, alpha=1.0): self.alpha=alpha
    def fit(self,X,y):
        y=np.asarray(y)
        pos=np.asarray(X[y==1].sum(axis=0)).ravel()+self.alpha
        neg=np.asarray(X[y==0].sum(axis=0)).ravel()+self.alpha
        self.r_=np.log((pos/pos.sum())/(neg/neg.sum()))
        return self
    def transform(self,X):
        check_is_fitted(self,'r_')
        return X.multiply(self.r_).tocsr()
