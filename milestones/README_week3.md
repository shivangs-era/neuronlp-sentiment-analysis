# Week 3 · Sentiment Analyzer web app

**Goal:** turn the selected Week 2 model into a functional web app for single reviews and batch CSV analysis.

[Open the public app](https://neuronlp-shivang.streamlit.app/) · [Watch the Week 3 demonstration](evidence/NeuroNLP_Week3_Demo.mp4) · [App source](app.py) · [Installation and tests](APP_README.md)

## Deliverables

- Single-review input displays positive/negative sentiment, model score and a chart of influential words and phrases.
- CSV batch upload supports text-column selection, per-row results, summary counts, and download.
- Empty/short reviews, malformed or empty CSVs, wrong extensions and blank rows are handled with clear warnings or errors.
- The saved classifier is loaded through Streamlit's resource cache. The app includes file-size, row-count and input-size limits.
- Dependencies are pinned in [requirements.txt](requirements.txt).

![Single-review screen with influential features](evidence/NeuroNLP_Single.png)

![Batch CSV screen with summary and download](evidence/NeuroNLP_CSV.png)

## Validation

The recorded browser audit tested a 20-row held-out IMDb CSV with nine positive and eleven negative predictions; all 20 labels and scores matched direct model calls in their original order. The public demo uses five separate illustrative reviews to avoid publishing dataset texts. Its Week 3 cut is an excerpt of the actual recorded app session, with a short title/end hold. It is not a new test or a recording of the private 20-row validation. The complete test evidence is [here](verification/audit.json).

The live app uses the archived Week 2 pipeline, not the separate experimental rating-context model. See the [app README](APP_README.md) for setup details, known limitations and test commands.

[Previous: Week 2](README_week2.md) · [Next: Week 4](README_week4.md)
