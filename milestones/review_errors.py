"""Reconstruct the original error sample by position. Keep the output local."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from neuronlp_data import load_split
from sklearn.metrics import confusion_matrix

HERE = Path(__file__).resolve().parent
REF = (
    HERE.parent
    / "experiments"
    / "rating-context"
    / "reference"
    / "week2_predictions.txt"
)
CSV_SHA = "dfc447764f82be365fa9c2beef4e8df89d3919e3da95f5088004797d79695aa2"


def original_errors(csv):
    with csv.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CSV_SHA:
            raise ValueError("Use the original IMDb CSV in its recorded order.")
    _, test = load_split(csv)
    predictions = np.loadtxt(REF, dtype=np.int64)
    if predictions.shape != (len(test),) or confusion_matrix(
        test.label, predictions
    ).tolist() != [[4492, 447], [372, 4605]]:
        raise ValueError("Unexpected archived Week 2 prediction vector.")
    positions = (
        pd.Series(np.flatnonzero(test.label.to_numpy() != predictions))
        .sample(5, random_state=42)
        .to_numpy()
    )
    sample = test.iloc[positions][["review", "sentiment"]].copy()
    sample["prediction"] = np.where(predictions[positions] == 1, "positive", "negative")
    return sample


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    args = p.parse_args()
    sample = original_errors(args.csv)
    dest = HERE / "private" / "week2-errors.txt"
    dest.parent.mkdir(exist_ok=True)
    with dest.open("x", encoding="utf-8") as f:
        for i, row in enumerate(sample.itertuples(), 1):
            print(i, "| dataset", row.sentiment, "| predicted", row.prediction, file=f)
            print(row.review, file=f)
            print(
                "\nWhich phrase gives the verdict? What pulls the other way? What remains ambiguous?\n",
                file=f,
            )
    print("Five errors written for local reading at", dest.name)
