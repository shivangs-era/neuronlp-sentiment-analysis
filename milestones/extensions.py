"""Optional, isolated experiments. No test predictions, threshold changes or model exports."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from neuronlp_data import clean_text, load_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits


def scores(y, p):
    return {
        "n": len(y),
        "correct": int((y == p).sum()),
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro"),
    }


def lr(c=1.0):
    return LogisticRegression(max_iter=1000, C=c, random_state=42)


def stopword(dev, val):
    result = {}
    for sw in (None, "english"):
        model = Pipeline(
            [
                ("count", CountVectorizer(max_features=10000, stop_words=sw)),
                ("lr", lr()),
            ]
        )
        model.fit(dev.clean_review, dev.label)
        result[sw or "keep"] = scores(val.label, model.predict(val.clean_review))
    return result


def tfidf():
    return TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100000,
        sublinear_tf=True,
    )


def grid(dev, val):
    # Caching only reuses transformations on the same fold with identical parameters.
    with TemporaryDirectory() as tmp:
        estimator = Pipeline([("tfidf", tfidf()), ("lr", lr())], memory=tmp)
        search = GridSearchCV(
            estimator,
            {"lr__C": [1.0, 10.0], "tfidf__min_df": [2, 5]},
            cv=StratifiedKFold(3, shuffle=True, random_state=17),
            scoring="f1_macro",
            refit=True,
            n_jobs=1,
            error_score="raise",
            verbose=1,
        )
        search.fit(dev.review, dev.label)
        result = search.cv_results_
        return {
            "metric": "macro_f1",
            "cv": "3 shuffled stratified folds on development only, seed 17",
            "candidates": [
                dict(p, mean=float(m), sd=float(s))
                for p, m, s in zip(
                    result["params"],
                    result["mean_test_score"],
                    result["std_test_score"],
                )
            ],
            "chosen": search.best_params_,
            "validation": scores(val.label, search.predict(val.review)),
        }


def embeddings(dev, val):
    import torch
    from app import MODEL, MODEL_REVISION
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(2)
    fit, _ = train_test_split(dev, train_size=1200, stratify=dev.label, random_state=23)
    check, _ = train_test_split(
        val, train_size=300, stratify=val.label, random_state=23
    )
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    encoder = AutoModel.from_pretrained(MODEL, revision=MODEL_REVISION).eval()

    @torch.inference_mode()
    def embed(series):
        rows = []
        for i in range(0, len(series), 16):
            tokens = tok(
                series.iloc[i : i + 16].tolist(),
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            hidden = encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            rows.append(
                torch.nn.functional.normalize(
                    (hidden * mask).sum(1) / mask.sum(1), dim=1
                )
            )
        return torch.cat(rows).numpy()

    features = embed(fit.review)
    output = lr().fit(features, fit.label).predict(embed(check.review))
    v = tfidf()
    control = (
        lr()
        .fit(v.fit_transform(fit.review), fit.label)
        .predict(v.transform(check.review))
    )
    return {
        "checkpoint": MODEL,
        "revision": MODEL_REVISION,
        "train": len(fit),
        "validation": len(check),
        "subsample": "Stratified training and validation subsets, seed 23. Each logistic head uses C=1.",
        "features": "Frozen SST-2 DistilBERT mean over non-padding tokens including special tokens. 128 tokens maximum. Unit norm.",
        "dimensions": features.shape[1],
        "embedding_lr": scores(check.label, output),
        "tfidf_bigram_lr_full_text": scores(check.label, control),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("experiment", choices=["stopword", "grid", "embeddings"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose a new output path.")
    with args.csv.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != "dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2":
        raise ValueError("Use the original IMDb 50K CSV.")
    train, _ = load_split(args.csv)
    dev, val = train_test_split(
        train, test_size=0.2, random_state=7, stratify=train.label
    )
    func = {"grid": grid, "stopword": stopword, "embeddings": embeddings}[
        args.experiment
    ]
    with threadpool_limits(limits=1, user_api="blas"):
        report = {
            "experiment": args.experiment,
            "csv_sha256": digest,
            "development": len(dev),
            "validation_pool": len(val),
            "test_evaluations": 0,
            "result": func(dev, val),
        }
    print(json.dumps(report, indent=2))
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
