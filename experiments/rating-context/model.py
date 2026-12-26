"""Learn how local evidence and explicit ratings affect the review's overall label."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from review_signals import features, ratings, RATING_FEATURES, SEGMENTS, mixed_proxy, clean_text, _PIVOT
from scoring import ReviewScorer

BASE = ['Whole review']
DUAL = BASE + ['Normalized word score']
SEG = SEGMENTS + [s+' (normalized)' for s in SEGMENTS]
SPECS = {
    'recalibrated': BASE,
    'ratings': BASE + RATING_FEATURES,
    'context': BASE + SEGMENTS,
    'combined': BASE + RATING_FEATURES + SEGMENTS,
    'dual': DUAL,
    'dual_ratings': DUAL + RATING_FEATURES,
    'dual_context': DUAL + SEG,
    'dual_combined': DUAL + RATING_FEATURES + SEG,
}
CANDIDATES = ['combined', 'dual_combined']

@dataclass
class SentimentModel:
    scorer: ReviewScorer
    head: LogisticRegression
    name: str
    @property
    def classes_(self):
        return self.head.classes_

    def inputs(self, texts):
        if isinstance(texts,str):
            raise TypeError('Pass a list of review strings.')
        f=features(self.scorer,texts,extended=self.name.startswith('dual'),context=True)
        return pd.DataFrame(f)[SPECS[self.name]]

    def predict(self, texts):
        return self.head.predict(self.inputs(texts))

    def predict_proba(self, texts):
        return self.head.predict_proba(self.inputs(texts))

    def explain(self, text):
        row=self.inputs([text]).iloc[0]
        values=row.to_numpy()*self.head.coef_[0]
        return {name:float(v) for name,v in zip(row.index,values) if v != 0}

def train_head(x, y, spec):
    return LogisticRegression(C=1., max_iter=1000, random_state=42).fit(x[SPECS[spec]],y)

def slices(texts):
    cleaned=[clean_text(t) for t in texts]
    rated=np.array([bool(ratings(t)) for t in texts])
    both=np.array([mixed_proxy(t) for t in cleaned])
    return {
        'all':np.ones(len(texts),dtype=bool), 'rating_present':rated, 'no_rating':~rated,
        'contrast_marker':np.array([bool(_PIVOT.search(t)) for t in cleaned]),
        'mixed_proxy':both, 'mixed_no_rating':both & ~rated,
    }

def measure(y,pred,groups):
    y, pred = map(np.asarray,(y,pred))
    report={}
    for tag,mask in groups.items():
        if not mask.any():
            continue
        a,b=y[mask],pred[mask]
        report[tag]={'n':int(len(a)), 'correct':int((a==b).sum()),
                     'accuracy':float(accuracy_score(a,b)),
                     'macro_f1':float(f1_score(a,b,average='macro',labels=[0,1],zero_division=0)),
                     'confusion':confusion_matrix(a,b,labels=[0,1]).tolist()}
    return report

def benchmark(x, y, ev, evaluation, specs):
    groups=slices(evaluation.review)
    scores={'week2':measure(evaluation.label,ev['Whole review'].values>0,groups)}
    for key in specs:
        head = train_head(x,y,key)
        scores[key]=measure(evaluation.label,head.predict(ev[SPECS[key]]),groups)
    return scores
