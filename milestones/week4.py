"""Fair reference benchmark. The selected classical model and transformer see the same 300 locked test rows."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from joblib import load
from neuronlp_data import load_split
from sklearn.metrics import accuracy_score, f1_score
from transformers import pipeline

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv", type=Path)
parser.add_argument(
    "--out", type=Path, default=ROOT / "runs" / "week4", help="New directory"
)
parser.add_argument(
    "--model",
    type=Path,
    default=os.environ.get("NEURONLP_MODEL", ROOT / "sentiment_pipeline.joblib"),
)
args = parser.parse_args()
CSV = args.csv
with CSV.open("rb") as handle:
    if (
        hashlib.file_digest(handle, "sha256").hexdigest()
        != "dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2"
    ):
        raise ValueError("Use the exact IMDb CSV for this benchmark.")
args.out.mkdir(exist_ok=False, parents=True)
_, test = load_split(CSV)
sample = test.sample(n=300, random_state=42)
texts = sample.review.tolist()
labels = sample.label.tolist()
classical = load(args.model)
modelname = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
revision = "714eb0fa89d2f80546fda750413ed43d93601a13"
torch.set_num_threads(2)
transformer = pipeline(
    "sentiment-analysis", model=modelname, revision=revision, device=-1
)
# Both models warm up once. Time single-review predictions excluding downloads/loading.
classical.predict([texts[0]])
transformer(texts[0], truncation=True, max_length=512)
start = time.perf_counter()
cp = [int(classical.predict([t])[0]) for t in texts]
t1 = time.perf_counter() - start
start = time.perf_counter()
hp = []
for i, t in enumerate(texts):
    result = transformer(t, truncation=True, max_length=512)[0]
    hp.append(1 if result["label"] == "POSITIVE" else 0)
    if (i + 1) % 50 == 0:
        print("Transformer", i + 1, "/ 300", flush=True)
t2 = time.perf_counter() - start
results = [
    {
        "model": "Selected classical classifier",
        "accuracy": accuracy_score(labels, cp),
        "macro_f1": f1_score(labels, cp, average="macro"),
        "ms_per_review": 1000 * t1 / len(texts),
    },
    {
        "model": modelname,
        "accuracy": accuracy_score(labels, hp),
        "macro_f1": f1_score(labels, hp, average="macro"),
        "ms_per_review": 1000 * t2 / len(texts),
    },
]
with args.model.open("rb") as handle:
    trained_sha = hashlib.file_digest(handle, "sha256").hexdigest()
metrics = {
    "model_sha256": trained_sha,
    "n": 300,
    "seed": 42,
    "device": "CPU; torch threads=2",
    "timing": "single-review inference after one warmup; model load excluded",
    "transformer_max_tokens": 512,
    "transformer_revision": revision,
    "results": results,
    "disagreements": int(np.sum(np.array(cp) != np.array(hp))),
    "sample_indices": sample.index.tolist(),
}
(args.out / "week4_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
