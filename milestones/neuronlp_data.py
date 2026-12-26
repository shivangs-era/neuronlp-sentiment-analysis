"""Shared, deterministic input preparation for all project milestones."""
import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split

PUNCT = str.maketrans({c: ' ' for c in string.punctuation})
def clean_text(text):
    text = re.sub(r'<br\s*/?>', ' ', str(text).lower(), flags=re.I)
    return ' '.join(text.translate(PUNCT).split())

def load_split(csv_path):
    df = pd.read_csv(csv_path)
    work = df[['review','sentiment']].dropna().copy()
    work = work[work['sentiment'].isin(['positive','negative'])]
    work['clean_review'] = work['review'].map(clean_text)
    work = work[work['clean_review'].str.len() > 0].drop_duplicates('clean_review').reset_index(drop=True)
    work['label'] = work['sentiment'].map({'positive':1,'negative':0})
    train, test = train_test_split(work, test_size=.2, random_state=42, stratify=work['label'])
    assert len(train)==39660 and len(test)==9916
    assert not set(train.clean_review).intersection(test.clean_review)
    return train, test
