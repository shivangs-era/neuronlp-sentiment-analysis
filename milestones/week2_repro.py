"""Reproducible Week 2 experiment with isolated runs and one predeclared research candidate."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump, load
from nb_weights import NBLogRatio
from neuronlp_data import clean_text, load_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
CSV_SHA = "dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path)
parser.add_argument(
    "--out",
    type=Path,
    default=HERE / "runs" / "week2",
    help="New directory, never an existing run",
)
args = parser.parse_args()
CSV = args.csv
with CSV.open("rb") as handle:
    if hashlib.file_digest(handle, "sha256").hexdigest() != CSV_SHA:
        raise ValueError(
            "Use the recorded IMDb CSV in its original byte order. See README_week2.md."
        )
ROOT = args.out
ROOT.mkdir(exist_ok=False, parents=True)
(ROOT / "private").mkdir()
train, test = load_split(CSV)
tr, val = train_test_split(train, test_size=0.2, random_state=7, stratify=train.label)
configs = ["Unigram LR", "Bigram LR", "Bigram NB", "NB-weighted bigram LR"]
V = ROOT / "validation_results.json"
T = ROOT / "test_results.json"
val_rows = []


def vect(name):
    if name == configs[3]:
        return CountVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2),
            binary=True,
            min_df=2,
            max_features=200000,
        )
    return TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 1) if name == configs[0] else (1, 2),
        min_df=2,
        max_features=100000,
        sublinear_tf=True,
    )


def classifier(name):
    if name == configs[2]:
        return MultinomialNB(alpha=0.5)
    return LogisticRegression(
        C=1.0 if name == configs[3] else 10.0, max_iter=1000, random_state=42
    )


def train_model(name, fit, eval):
    v = vect(name)
    X = v.fit_transform(fit.review)
    Y = v.transform(eval.review)
    clf = classifier(name)
    if name == configs[3]:
        nb = NBLogRatio().fit(X, fit.label)
        X = nb.transform(X)
        Y = nb.transform(Y)
        steps = [v, nb, clf]
    else:
        steps = [v, clf]
    clf.fit(X, fit.label)
    pred = clf.predict(Y)
    return make_pipeline(*steps), pred


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


for name in configs:
    start = time.perf_counter()
    p, pred = train_model(name, tr, val)
    row = {
        "model": name,
        "validation_accuracy": accuracy_score(val.label, pred),
        "validation_macro_f1": f1_score(val.label, pred, average="macro"),
        "train_seconds": time.perf_counter() - start,
    }
    val_rows.append(row)
    save(V, val_rows)
    print("VALIDATION", row, flush=True)
    del p, pred
save(V, val_rows)
selected = max(val_rows, key=lambda x: x["validation_macro_f1"])["model"]
print("Selected by validation macro F1:", selected, flush=True)
# Preserve best required TF-IDF comparison even if optional research classifier wins.
required_selected = max(
    [r for r in val_rows if r["model"] in configs[:3]],
    key=lambda x: x["validation_macro_f1"],
)["model"]
rows = []
for name in configs:
    p, pred = train_model(name, train, test)
    row = {
        "model": name,
        "test_accuracy": accuracy_score(test.label, pred),
        "test_macro_f1": f1_score(test.label, pred, average="macro"),
        "selected": name == selected,
    }
    if name == selected:
        dump(p, ROOT / "sentiment_pipeline.joblib", compress=3)
        np.save(ROOT / "private" / "selected_predictions.npy", pred)
    if name == required_selected:
        dump(p, ROOT / "tfidf_pipeline.joblib", compress=3)
    rows.append(row)
    save(T, rows)
    print("HELD OUT", row, flush=True)
    del p, pred
best = load(ROOT / "sentiment_pipeline.joblib")
pred = np.load(ROOT / "private" / "selected_predictions.npy")
if not np.array_equal(pred, best.predict(test.review)):
    raise RuntimeError("Reloaded model differs from saved predictions.")
clf = best.steps[-1][1]
terms = best.steps[0][1].get_feature_names_out()
coeff = (
    clf.coef_[0]
    if hasattr(clf, "coef_")
    else clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
)
if selected == configs[3]:
    coeff = coeff * best.steps[1][1].r_
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHART = ROOT / "charts"
CHART.mkdir(exist_ok=True)
neg = np.argsort(coeff)[:15]
pos = np.argsort(coeff)[-15:]
ids = np.r_[neg, pos]
plt.figure(figsize=(9, 9))
plt.barh(terms[ids], coeff[ids], color=["#e45b6b"] * 15 + ["#168b7b"] * 15)
plt.xlabel("Effective signed feature weight")
plt.title("15 strongest indicators for each class")
plt.tight_layout()
plt.savefig(CHART / "week2-weights.svg")
plt.close()
ConfusionMatrixDisplay.from_predictions(
    test.label, pred, display_labels=["negative", "positive"], cmap="Blues"
)
plt.title("Week 2 • Held-out confusion matrix")
plt.tight_layout()
plt.savefig(CHART / "week2-confusion.svg")
plt.close()
pd.DataFrame(rows).set_index("model")[["test_accuracy", "test_macro_f1"]].mul(
    100
).plot.barh(color=["#245aa8", "#168b7b"], figsize=(9, 4))
plt.xlim(75, 100)
plt.xlabel("Percent")
plt.axvline(87.4949576, color="#7b8494", linestyle="--", label="Week 1 accuracy")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(CHART / "week2-comparison.svg")
plt.close()
errors = test.iloc[np.flatnonzero(pred != test.label.to_numpy())].copy()
errors["prediction"] = pred[pred != test.label.to_numpy()]
errors.sample(5, random_state=42)[["review", "sentiment", "prediction"]].to_csv(
    ROOT / "private" / "five_errors.csv", index=True
)
examples = ["Excellent movie with brilliant acting.", "This was not good at all."]
reloaded = load(ROOT / "sentiment_pipeline.joblib")
assert np.array_equal(best.predict(examples), reloaded.predict(examples))
metrics = {
    "week1_accuracy": 0.8749495764421138,
    "split": {
        "train": len(train),
        "test": len(test),
        "validation": len(val),
        "seed": 42,
    },
    "validation": val_rows,
    "test": rows,
    "chosen": selected,
    "best_required_tfidf_variant": required_selected,
    "report": classification_report(
        test.label, pred, target_names=["negative", "positive"], output_dict=True
    ),
    "confusion_matrix": confusion_matrix(test.label, pred).tolist(),
    "positive_terms": [(terms[i], float(coeff[i])) for i in pos[::-1]],
    "negative_terms": [(terms[i], float(coeff[i])) for i in neg],
    "reloaded_examples": list(zip(examples, reloaded.predict(examples).tolist())),
}
save(ROOT / "week2_metrics.json", metrics)
print("WEEK2 DONE", json.dumps(rows), flush=True)


# A copied report must never show stale charts from the archived run.
def make_report(source, target):
    notebook = json.loads(source.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None)
    target.write_text(
        json.dumps(notebook, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


report_name = "NeuroNLP_Week2_Report.ipynb"
make_report(HERE / report_name, ROOT / report_name)
