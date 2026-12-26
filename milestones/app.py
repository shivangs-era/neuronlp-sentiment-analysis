"""NeuroNLP. Run with Streamlit and a trusted, locally generated Week 2 pipeline."""

import csv
import hashlib
import io
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from joblib import load
from neuronlp_data import clean_text

ROOT = Path(__file__).resolve().parent
MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 5000
MAX_WORDS = 15000
MAX_COLUMNS = 100
RESULT_COLUMNS = {"model_score", "sentiment_label"}
EXAMPLES = {
    "Praise": "The performances were brilliant, and the ending was unforgettable.",
    "Negation": "This movie was not good at all.",
    "Mixed opinion": "The visuals were impressive, but the story was painfully dull.",
}
COLORS = {"Positive": "#087969", "Negative": "#BC4057", "Skipped": "#728198"}
WARNING = "Enter 3 to 15,000 words, including at least three words with letters."
csv.field_size_limit(MAX_BYTES)


@st.cache_resource
def get_model():
    # Only a local administrator can choose a model. Never unpickle user uploads.
    return load(
        Path(os.environ.get("NEURONLP_MODEL", ROOT / "sentiment_pipeline.joblib"))
    )


@st.cache_resource
def get_transformer():
    from transformers import pipeline

    return pipeline(
        "sentiment-analysis", model=MODEL, revision=MODEL_REVISION, device=-1
    )


def valid_text(value):
    if not isinstance(value, str) or len(value) > MAX_BYTES:
        return False
    words = clean_text(value).split()
    return (
        3 <= len(words) <= MAX_WORDS
        and sum(any(c.isalpha() for c in w) for w in words) >= 3
    )


def classify(model, texts):
    proba = model.predict_proba(texts)
    indices = proba.argmax(axis=1)
    return [
        ("Positive" if model.classes_[i] == 1 else "Negative", float(proba[j, i]))
        for j, i in enumerate(indices)
    ]


def analyze_csv(data, filename):
    """Parse UTF-8 strictly. Preserve blank records, quotes, identifiers and leading zeros."""
    if not filename.lower().endswith(".csv"):
        raise ValueError("Choose a .csv file.")
    if not data:
        raise ValueError("Your CSV is empty.")
    if len(data) > MAX_BYTES:
        raise ValueError("Use a CSV of at most 2 MiB.")
    if b"\x00" in data:
        raise ValueError("Upload a UTF-8 text CSV.")
    try:
        rows = csv.reader(
            io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True
        )
        header = [s.strip() for s in next(rows, [])]
        if not header or not all(header) or len(set(header)) != len(header):
            raise ValueError(
                "Use a header with a unique, nonempty name for each column."
            )
        if len(header) > MAX_COLUMNS:
            raise ValueError(f"Use at most {MAX_COLUMNS} columns.")
        if RESULT_COLUMNS.intersection(header):
            raise ValueError(
                "Rename incoming sentiment_label or model_score columns before analysis."
            )
        records = []
        for n, row in enumerate(rows, 1):
            if n > MAX_ROWS:
                raise ValueError(f"Use at most {MAX_ROWS:,} rows per file.")
            if not row or (len(row) == 1 and not row[0].strip()):
                row = [""] * len(header)
            if len(row) != len(header):
                raise ValueError(
                    f"Data row {n} does not match the header. Quote text containing commas."
                )
            records.append(row)
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ValueError(
            "Could not read the CSV. Check UTF-8 encoding and quotation marks."
        ) from exc
    if not records:
        raise ValueError("Your CSV contains no data rows.")
    return pd.DataFrame(records, columns=header)


def batch_predictions(model, df, column):
    if column not in df.columns or RESULT_COLUMNS.intersection(df.columns):
        raise ValueError("Check the review and result column names.")
    out = df.copy()
    valid = out[column].map(valid_text)
    out["sentiment_label"] = "Skipped"
    out["model_score"] = np.nan
    if valid.any():
        results = classify(model, out.loc[valid, column].tolist())
        out.loc[valid, "sentiment_label"] = [r[0] for r in results]
        out.loc[valid, "model_score"] = [r[1] for r in results]
    return out


def download_csv(result):
    """Prefix spreadsheet formula triggers in input cells and column names."""

    def escape(value):
        if isinstance(value, str) and (
            value.startswith(("\t", "\r", "\n"))
            or value.lstrip(" \t\r\n\v\f\ufeff").startswith(("=", "+", "-", "@"))
        ):
            return "'" + value
        return value

    safe = result.map(escape)
    safe.columns = [escape(c) for c in result.columns]
    return safe.to_csv(index=False, quoting=csv.QUOTE_ALL).encode("utf-8")


def evidence(model, text):
    """Signed contributions to the positive logit. Display the eight largest by magnitude."""
    vec = model.steps[0][1]
    clf = model.steps[-1][1]
    x = vec.transform([text]).tocoo()
    weights = (
        clf.coef_[0]
        if hasattr(clf, "coef_")
        else clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    )
    if len(model.steps) == 3 and hasattr(model.steps[1][1], "r_"):
        weights = weights * model.steps[1][1].r_
    terms = vec.get_feature_names_out()
    entries = [
        (terms[col], float(val * weights[col])) for col, val in zip(x.col, x.data)
    ]
    return pd.DataFrame(
        sorted(entries, key=lambda p: abs(p[1]), reverse=True)[:8],
        columns=["Feature", "Contribution"],
    ).set_index("Feature")


def display_prediction(label, score):
    shown = f"{score:.2%}" if score < 0.99995 else ">99.99%"
    (st.success if label == "Positive" else st.error)(
        f"**{label}**  ·  Model score **{shown}**"
    )


def choose_example(key, example):
    st.session_state[key] = example


def review_field(prefix, label):
    key = prefix + "-review"
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.markdown("Try an example")
        for name, example in EXAMPLES.items():
            st.button(
                name,
                key=f"{prefix}-{name}",
                on_click=choose_example,
                args=(key, example),
            )
    return st.text_area(
        label, key=key, height=100, placeholder="Enter at least three words…"
    )


def render_single(classical):
    review = review_field("single", "Movie or product review")
    if not st.button("Analyze", key="single-analyze", type="primary"):
        return
    if not valid_text(review):
        st.warning(WARNING)
        return
    label, score = classify(classical, [review])[0]
    display_prediction(label, score)
    ev = evidence(classical, review).reset_index()
    if ev.empty:
        st.info("No recognized features. Only the model intercept contributed.")
        return
    st.markdown("**Words and phrases influencing this result**")
    st.caption(
        "Bars to the left favor negative sentiment. Bars to the right favor positive sentiment."
    )
    chart = (
        alt.Chart(ev)
        .mark_bar(cornerRadius=3, size=14)
        .encode(
            y=alt.Y(
                "Feature:N",
                title=None,
                sort=ev.Feature.tolist(),
                axis=alt.Axis(labelLimit=220),
            ),
            x=alt.X(
                "Contribution:Q",
                title="Contribution to the positive logit",
                axis=alt.Axis(tickCount=8),
            ),
            color=alt.condition(
                "datum.Contribution >= 0",
                alt.value(COLORS["Positive"]),
                alt.value(COLORS["Negative"]),
            ),
            tooltip=["Feature", alt.Tooltip("Contribution:Q", format=".3f")],
        )
        .properties(height=alt.Step(22))
    )
    st.altair_chart(chart, width="stretch")


def render_batch(classical):
    uploaded = st.file_uploader(
        "Upload a review CSV",
        type=["csv"],
        max_upload_size=2,
        help="UTF-8 with a header. Up to 5,000 rows and 100 columns. Blank or invalid reviews stay in the results as Skipped.",
    )
    if uploaded is None:
        st.session_state.pop("batch", None)
        return
    data = uploaded.getvalue()
    try:
        df = analyze_csv(data, uploaded.name)
    except ValueError as exc:
        st.session_state.pop("batch", None)
        st.error(str(exc))
        return
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        names = df.columns.tolist()
        column = st.selectbox(
            "Review column",
            names,
            index=names.index("review") if "review" in names else 0,
        )
    key = (hashlib.sha256(data).hexdigest(), column)
    if st.session_state.get("batch", (None,))[0] != key:
        st.session_state.pop("batch", None)
    with right:
        if st.button("Analyze CSV", type="primary", width="stretch"):
            st.session_state["batch"] = (key, batch_predictions(classical, df, column))
    if "batch" not in st.session_state:
        return
    result = st.session_state["batch"][1]
    counts = result.sentiment_label.value_counts()
    if counts.get("Skipped", 0):
        st.warning(f"Skipped {counts['Skipped']} blank or invalid reviews. {WARNING}")
    table, summary = st.columns([2, 1], gap="medium")
    with table:
        st.markdown(f"**Review results** · {len(result):,} rows")
        st.dataframe(
            result,
            hide_index=True,
            width="stretch",
            height="auto",
            column_config={
                "sentiment_label": "Prediction",
                "model_score": st.column_config.NumberColumn("Score", format="%.3f"),
            },
        )
        st.download_button(
            "Download results",
            download_csv(result),
            file_name="sentiment-results.csv",
            mime="text/csv",
            on_click="ignore",
        )
    with summary:
        st.markdown("**Prediction counts**")
        frame = pd.DataFrame(
            [
                {"Label": s, "Count": int(counts.get(s, 0))}
                for s in COLORS
                if s != "Skipped" or s in counts
            ]
        )
        base = alt.Chart(frame).encode(
            x=alt.X(
                "Label:N", title=None, sort=list(COLORS), axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y(
                "Count:Q",
                title=None,
                axis=alt.Axis(tickMinStep=1),
                scale=alt.Scale(domain=[0, int(counts.max()) * 1.2]),
            ),
            tooltip=["Label", "Count"],
        )
        bars = base.mark_bar(
            size=42, cornerRadiusTopLeft=4, cornerRadiusTopRight=4
        ).encode(
            color=alt.Color(
                "Label:N",
                scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values())),
                legend=None,
            )
        )
        st.altair_chart(
            (bars + base.mark_text(dy=-10).encode(text="Count:Q")).properties(
                height=180
            ),
            width="stretch",
        )


def render_compare(classical):
    review = review_field("compare", "Review for comparison")
    if not st.button("Compare models", key="compare-analyze", type="primary"):
        return
    if not valid_text(review):
        st.warning(WARNING)
        return
    left, right = st.columns(2)
    with left:
        st.subheader("Classical classifier")
        st.caption("Week 2 · IMDb training reviews")
        display_prediction(*classify(classical, [review])[0])
    with right:
        st.subheader("DistilBERT")
        st.caption("Transformer · Fine-tuned on SST-2")
        try:
            with st.spinner("Running DistilBERT…"):
                result = get_transformer()(review, truncation=True, max_length=512)[0]
        except Exception as exc:
            st.warning(
                f"Transformer is currently unavailable ({type(exc).__name__}). Classical prediction still works."
            )
        else:
            display_prediction(result["label"].title(), result["score"])
    st.caption(
        "DistilBERT reads up to 512 tokens. Longer text is truncated. Scores from the two models are uncalibrated."
    )


def main():
    st.set_page_config(page_title="NeuroNLP | Sentiment Studio", layout="wide")
    st.html(
        "<style>.stMainBlockContainer {padding-top: 3.6rem; padding-bottom: 2rem;}</style>"
    )
    st.title("NeuroNLP · Sentiment Studio")
    st.caption(
        "Explore a prediction, analyze a CSV or compare two models. Scores show model preference and can be wrong."
    )
    try:
        classical = get_model()
    except (FileNotFoundError, OSError, ValueError):
        st.error(
            "Model unavailable. Check NEURONLP_MODEL or train a local Week 2 pipeline."
        )
        return
    single, batch, compare = st.tabs(["Single review", "CSV batch", "Compare models"])
    with single:
        render_single(classical)
    with batch:
        render_batch(classical)
    with compare:
        render_compare(classical)
    with st.expander("How it works"):
        st.write(
            "The classical pipeline learns which words and word pairs favor each label. The comparison uses a separate transformer. Mixed opinions, sarcasm and product reviews can confuse both models. A high score does not guarantee a correct answer."
        )


if __name__ == "__main__":
    main()
