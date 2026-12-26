"""Frozen-model transfer test on UCI Amazon and Yelp, with aggregate results only.

No UCI IMDb data, fitting, threshold selection or three-word UI filter.
Remove all duplicate copies after the first normalized sentence across domains.
Exclude every member of a conflicting group and exact matches to IMDb 50K.
"""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from model import measure
from neuronlp_data import clean_text
from review_signals import ratings
from train_context import CSV_DIGEST, paired

UCI_DIGEST = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
ORIGINAL = {
    "classic": "d13a009a2e79b5aa09c35a4ec9659d58a37b659bf4311fc0f894f610704b892d",
    "context": "75279a3ef5f296bb0dcf7e1e70e1dd8474360d166cd5e743ea76afbb0afedf16",
}
DOMAINS = {"amazon": "amazon_cells_labelled.txt", "yelp": "yelp_labelled.txt"}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dataset(archive, imdb):
    if digest(archive) != UCI_DIGEST or digest(imdb) != CSV_DIGEST:
        raise ValueError("The original UCI zip and IMDb CSV are required.")
    film = set(pd.read_csv(imdb, usecols=["review"]).review.map(clean_text))
    rows = []
    with ZipFile(archive) as z:
        for domain, member in DOMAINS.items():
            text = z.read("sentiment labelled sentences/" + member).decode("utf-8-sig")
            for line in text.splitlines():
                raw, y = line.rsplit("\t", 1)
                if y not in {"0", "1"}:
                    raise ValueError("Unexpected label")
                rows.append((domain, raw, clean_text(raw), int(y)))
    frame = pd.DataFrame(rows, columns=["domain", "text", "clean", "label"])
    if frame.groupby("domain").size().to_dict() != {"amazon": 1000, "yelp": 1000}:
        raise ValueError("Unexpected domain sizes")
    drops = {}
    for name, mask in [
        ("empty", frame.clean.eq("")),
        ("imdb_exact", frame.clean.isin(film)),
        ("conflicting_labels", frame.groupby("clean").label.transform("nunique").gt(1)),
        ("duplicate", frame.clean.duplicated()),
    ]:
        drop = mask.loc[frame.index]
        drops[name] = int(drop.sum())
        frame = frame.loc[~drop].copy()
    assert frame.clean.is_unique and not set(frame.clean).intersection(film)
    return frame, drops


def run(args):
    paths = {"classic": args.classic, "context": args.context}
    hashes = {key: digest(path) for key, path in paths.items()}
    if hashes != ORIGINAL and not args.local_refit:
        raise ValueError(
            "Different artifacts. For a separate trusted local run, use --local-refit."
        )
    frame, drops = dataset(args.uci, args.imdb)
    # Only trusted models should ever be deserialized.
    a, b = [joblib.load(p) for p in paths.values()]
    texts = frame.text.tolist()
    before, after = a.predict(texts), b.predict(texts)
    y = frame.label.to_numpy()
    masks = {d: frame.domain.eq(d).to_numpy() for d in DOMAINS}
    masks["pooled"] = np.ones(len(y), dtype=bool)
    return {
        "source": "https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences",
        "protocol": "Frozen binary predictions. UCI Amazon and Yelp only. All lengths. Normalized deduplication and IMDb exact-match exclusion. No tuning.",
        "digests": dict(hashes, uci=UCI_DIGEST, imdb=CSV_DIGEST),
        "original_models": hashes == ORIGINAL,
        "input": 2000,
        "removed": drops,
        "retained": len(frame),
        "rating_detected": sum(bool(ratings(t)) for t in texts),
        "below_three_words": int((frame.clean.str.split().str.len() < 3).sum()),
        "week2": measure(y, before, masks),
        "context": measure(y, after, masks),
        "paired": {key: paired(y, before, after, mask) for key, mask in masks.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("imdb", "uci", "classic", "context", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--local-refit",
        action="store_true",
        help="Permit different trusted models and record their hashes.",
    )
    args = parser.parse_args()
    report = run(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report, indent=2))
