"""Check original artifacts against archived metrics and a separate Week 2 refit.

Only trusted local models are supported. No review text is written.
"""

import argparse
import collections
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from external_eval import ORIGINAL, digest
from model import measure
from neuronlp_data import clean_text, load_split
from review_signals import RATING_FEATURES
from scoring import folds
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from train_context import CSV_DIGEST
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("imdb", "classic", "archive", "refit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    milestones = root.parents[1] / "milestones"
    csv = args.imdb
    archive = args.archive
    context = archive / "models/context_sentiment.joblib"
    if (
        digest(csv) != CSV_DIGEST
        or digest(args.classic) != ORIGINAL["classic"]
        or digest(context) != ORIGINAL["context"]
    ):
        raise ValueError("Require recorded IMDb CSV and frozen classifiers.")
    if args.out.exists():
        raise FileExistsError("Choose a new output path.")
    train, test = load_split(csv)
    dev, val = train_test_split(
        train, test_size=0.2, random_state=7, stratify=train.label
    )
    raw = pd.read_csv(csv)
    clean = raw.review.map(clean_text)
    data = dict(
        raw_rows=len(raw),
        sentiments=raw.sentiment.value_counts().to_dict(),
        null_cells=int(raw.isna().sum().sum()),
        raw_duplicates=int(raw.review.duplicated().sum()),
        normalized_duplicates=int(clean.duplicated().sum()),
        conflicting_groups=int((raw.groupby(clean).sentiment.nunique() > 1).sum()),
        empty=int(clean.eq("").sum()),
        other_tag_pattern_rows=int(
            raw.review.str.replace(r"<br\s*/?>", " ", case=False, regex=True)
            .str.contains(r"</?[a-zA-Z][^<>]*>")
            .sum()
        ),
        train=len(train),
        test=len(test),
        train_test_text_overlap=len(set(train.clean_review) & set(test.clean_review)),
        development_validation_overlap=len(
            set(dev.clean_review) & set(val.clean_review)
        ),
    )
    for name, d in [("development", dev), ("training", train)]:
        checks = []
        cov = np.zeros(len(d), int)
        for i, j in folds(d.label.to_numpy()):
            cov[j] += 1
            checks.append(
                dict(
                    fit=len(i),
                    held=len(j),
                    overlap=len(
                        set(d.iloc[i].clean_review) & set(d.iloc[j].clean_review)
                    ),
                )
            )
        assert np.all(cov == 1)
        data[name + "_folds"] = checks
    classic = joblib.load(args.classic)
    old = classic.predict(test.review)
    truth = test.label.to_numpy()
    f2 = args.refit
    new = np.load(f2 / "private/selected_predictions.npy", allow_pickle=False)
    saved = np.loadtxt(root / "reference/week2_predictions.txt", dtype=int)
    bin_saved = np.load(archive / "reference/week2_predictions.npy", allow_pickle=False)
    assert np.array_equal(old, saved) and np.array_equal(old, bin_saved)
    indices = (
        pd.Series(np.flatnonzero(old != truth)).sample(5, random_state=42).to_numpy()
    )
    sample = test.iloc[indices]
    refit = joblib.load(f2 / "sentiment_pipeline.joblib")
    terms1 = set(classic.steps[0][1].vocabulary_)
    terms2 = set(refit.steps[0][1].vocabulary_)
    diff = sorted(terms1 - terms2) + sorted(terms2 - terms1)
    assert np.array_equal(new, refit.predict(test.review))
    freq = (
        CountVectorizer(
            ngram_range=(1, 2), binary=True, preprocessor=clean_text, vocabulary=diff
        )
        .transform(train.review)
        .sum(axis=0)
        .A1
        if diff
        else []
    )
    basis = json.load(open(milestones / "week2_metrics.json"))
    vec, nb, clf = [x[1] for x in classic.steps]
    coeff = nb.r_ * clf.coef_[0]
    terms = vec.get_feature_names_out()
    for key, idx in [
        ("positive_terms", np.argsort(coeff)[-15:][::-1]),
        ("negative_terms", np.argsort(coeff)[:15]),
    ]:
        assert [el[0] for el in basis[key]] == terms[idx].tolist() and np.allclose(
            [el[1] for el in basis[key]], coeff[idx]
        )
    w2 = dict(
        model_sha256=digest(args.classic),
        reloaded_predictions_match_public=int((old == saved).sum()),
        reloaded_predictions_match_private=int((old == bin_saved).sum()),
        correct=int((truth == old).sum()),
        confusion=confusion_matrix(truth, old).tolist(),
        confirmed_feature_weights=30,
        refit_disagreements=int((old != new).sum()),
        exclusive_terms_each=len(diff) // 2,
        differing_terms_document_frequency_histogram={
            str(int(k)): int(v) for k, v in collections.Counter(freq).items()
        },
        sample_true=sample.label.tolist(),
        sample_classical=old[indices].tolist(),
    )
    updated = joblib.load(context)
    inputs = updated.inputs(test.review)
    outputs = updated.head.predict(inputs)
    rated = inputs["Explicit rating"].eq(1).to_numpy()
    mask = inputs.copy()
    mask[RATING_FEATURES] = 0
    dropped = updated.head.predict(mask)
    a = updated.inputs(["3/10", "9/10"])
    check = dict(
        rating_example_classic=classic.predict_proba(["3/10", "9/10"])[:, 1].tolist(),
        rating_example_context=updated.head.predict_proba(a)[:, 1].tolist(),
        sample_context=outputs[indices].tolist(),
        rating_rows=int(rated.sum()),
        several_ratings=int(inputs["Several ratings"].sum()),
        disagree_ratings=int(inputs["Ratings disagree"].sum()),
        labels_changed_zeroing_rating_channels=int((dropped != outputs).sum()),
        rating_rows_with_signals=measure(truth, outputs, {"rated": rated})["rated"],
        rating_rows_without_channels=measure(truth, dropped, {"rated": rated})["rated"],
        explanation="Diagnostic only. The frozen head receives zeros for the four rating channels. Text features remain unchanged.",
    )
    b = AutoTokenizer.from_pretrained(
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        revision="714eb0fa89d2f80546fda750413ed43d93601a13",
    )
    s = test.sample(n=300, random_state=42)
    assert (
        s.index.tolist()
        == json.load(open(milestones / "week4_metrics.json"))["sample_indices"]
    )
    lengths = [
        len(x)
        for x in b(s.review.tolist(), padding=False, truncation=False, verbose=False)[
            "input_ids"
        ]
    ]
    result = {
        "data": data,
        "week2": w2,
        "rating": check,
        "week4": {
            "identical_sample_order": True,
            "inputs_over_512": sum(x > 512 for x in lengths),
            "max_tokens_including_special": max(lengths),
        },
    }
    print(json.dumps(result, indent=2))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
