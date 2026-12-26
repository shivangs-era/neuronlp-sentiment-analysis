"""Replay the captured experiment or refit both stages. See README.md."""
import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from model import SPECS, SentimentModel, measure, slices, train_head
from nb_weights import NBLogRatio
from neuronlp_data import clean_text, load_split
from review_signals import features
from scoring import folds, fit_scorer, ReviewScorer
from train_context import CSV_DIGEST, choose, final_comparison, save_outputs

ROOT = Path(__file__).resolve().parent
REF = ROOT / 'reference'


def recorded_terms(key):
    """Recover only the 200,000 training terms actually used for this particular fit."""
    with gzip.open(REF / 'feature_sets.json.gz', 'rt', encoding='utf-8') as fh:
        table = json.load(fh)
    bit = 1 << table['keys'].index(key)
    terms = sorted(t for t, mask in table['membership'].items() if mask & bit)
    if len(terms) != 200_000:
        raise ValueError('Unexpected feature count for ' + key)
    return terms


def refit(data, key, fresh):
    y = data.label.to_numpy()
    if fresh:
        return fit_scorer(data.review, y)
    # Replay the vocabulary at this partition's cutoff. All model weights are refit.
    vec = CountVectorizer(preprocessor=clean_text, ngram_range=(1, 2), binary=True,
                          vocabulary=recorded_terms(key))
    x = vec.fit_transform(data.review)
    nb = NBLogRatio().fit(x, y)
    lr = LogisticRegression(C=1., max_iter=1000, random_state=42).fit(nb.transform(x), y)
    idf = TfidfTransformer()
    other = LogisticRegression(C=10., max_iter=1000, random_state=42)
    other.fit(idf.fit_transform(x), y)
    return ReviewScorer(vec, nb.r_ * lr.coef_[0], float(lr.intercept_[0]), idf,
                        other.coef_[0], float(other.intercept_[0]))


def fold_task(task):
    fit, hold, key, fresh = task
    with threadpool_limits(limits=1):
        scorer = refit(fit, key, fresh)
        out = pd.DataFrame(features(scorer, hold.review), index=hold.index)
    print('Completed', key, flush=True)
    return out


def fit_partition(data, key, fresh, jobs, candidates):
    tasks = [(data.iloc[i], data.iloc[j], f'{key}.{k}', fresh)
             for k, (i, j) in enumerate(folds(data.label.to_numpy()))]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            parts = list(pool.map(fold_task, tasks))
    else:
        parts = list(map(fold_task, tasks))
    oof = pd.concat(parts, verify_integrity=True).loc[data.index]
    if len(oof) != len(data) or not np.isfinite(oof.to_numpy()).all():
        raise ValueError('Incomplete out-of-fold data')
    heads = {k: train_head(oof, data.label.to_numpy(), k) for k in candidates}
    return refit(data, f'{key}.-1', fresh), heads


def validate(scorer, heads, val):
    frame = pd.DataFrame(features(scorer, val.review), index=val.index)
    masks = slices(val.review)
    scores = {'week2': measure(val.label, frame['Whole review'].to_numpy() > 0, masks)}
    for key, head in heads.items():
        scores[key] = measure(val.label, head.predict(frame[SPECS[key]]), masks)
    return scores


def run(args):
    with args.csv.open('rb') as fh:
        digest = hashlib.file_digest(fh, 'sha256').hexdigest()
    if digest != CSV_DIGEST:
        raise ValueError('Different CSV bytes or row order. Use the original CSV from the README.')
    expected = json.loads((ROOT / 'metrics/context_results.json').read_text())
    train, test = load_split(args.csv)
    dev, val = train_test_split(train, test_size=.2, random_state=7, stratify=train.label)
    print('Development / validation / test:', len(dev), len(val), len(test), flush=True)
    if args.mode == 'replay':
        # Only open trusted model files. Both are from this export.
        scorer, heads = joblib.load(REF / 'validation_models.joblib')
    else:
        scorer, heads = fit_partition(dev, 'dev', args.mode == 'fresh', args.jobs, SPECS)
    scores = validate(scorer, heads, val)
    choice = choose(scores)
    print('Selected on validation:', choice, scores[choice]['all'], flush=True)
    if args.mode == 'replay':
        model = joblib.load(ROOT / 'models/context_sentiment.joblib')
        if choice != model.name:
            raise RuntimeError('The validation selection differs from the saved model.')
    else:
        scorer, heads = fit_partition(train, 'full', args.mode == 'fresh', args.jobs, [choice])
        model = SentimentModel(scorer, heads[choice], choice)
    # Only now read the old model predictions for the paired comparison.
    previous = np.load(REF / 'week2_predictions.npy', allow_pickle=False)
    comparison = final_comparison(model, test, previous)
    print('Saved Week 2:', comparison['week2']['all'])
    print('Updated:', comparison['updated']['all'])
    print('Fixed / new / net:', *(comparison['paired']['all'][k]
                                 for k in ['fixed', 'new_errors', 'net']))
    matches = (choice == expected['selected'] and scores == expected['validation']
               and comparison == expected['comparison'])
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        save_outputs(model, scores, comparison, args.out)
    if not matches:
        raise SystemExit('At least one metric differs. Keep this run separate. See README.md.')
    print('MATCH: all recorded validation and test metrics, all slices and paired checks.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help='Path to the unmodified IMDB Dataset.csv')
    parser.add_argument('--mode', choices=['replay','refit','fresh'], default='replay')
    parser.add_argument('--jobs', type=int, choices=[1,2], default=1)
    parser.add_argument('--out', type=Path, help='Optional new directory for regenerated artifacts')
    with threadpool_limits(limits=1):
        run(parser.parse_args())
