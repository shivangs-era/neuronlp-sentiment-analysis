# SkillMe deliverable checklist

This checklist maps the four-week task guide to the artifacts in this repository. It is an evidence index, not a claim of platform approval, stipend eligibility or independent authorship.

| Week | Required deliverable | Evidence / status |
|---|---|---|
| 1 | Executable notebook; initial dataset exploration, preprocessing and no test leakage | [Notebook](../NeuroNLP_Week1_Evaluated.ipynb), [report](README_week1.md) |
| 1 | Histogram, balance, test accuracy over 85%, prediction function | [Length histogram](../review-lengths.png), [balance](../class-balance.png), [87.49% metrics](../metrics.json) |
| 1 | Five self-written examples with observations | [Five student-provided reviews](../personal_reviews.csv) · [actual refit predictions](../personal_review_results.json), 5/5 matched |
| 2 | At least three variants on identical split; accuracy and F1 | [Four variants](README_week2.md), [executed report](NeuroNLP_Week2_Report.ipynb) |
| 2 | Classification report, confusion matrix and top positive/negative features | [Metrics](week2_metrics.json), [matrix](charts/week2-confusion.svg), [weights](charts/week2-weights.svg) |
| 2 | Five error analysis, pipeline save/reload, explain precision/recall | [Report and private error-review procedure](README_week2.md), [pipeline](sentiment_pipeline.joblib), [verification](verification/audit.json) |
| 3 | Single review, confidence, CSV with column picker, chart and download | [Live app](https://neuronlp-shivang.streamlit.app/), [source](app.py), [screenshots](README_week3.md) |
| 3 | Errors, caching, requirements, 20-row test, run instructions | [App README](APP_README.md), [14 tests](test_app.py), [audit](verification/audit.json) |
| 4 | Notebook comparing identical 300 test reviews on accuracy and speed | [Executed report notebook](NeuroNLP_Week4_Comparison.ipynb), [benchmark script](week4.py), [metrics](week4_metrics.json) |
| 4 | Five transformer examples | [Five real predictions](verification/week4_personal_examples.json); notebook displays archived outputs and can rerun the same inputs |
| 4 | Compare mode, safe long-text handling, cache, README and screenshots | [Report](README_week4.md), [app source](app.py), [tests](test_app.py) |
| 4 | Working demo under 90 seconds showing single review, CSV and comparison | [49.64-second recorded demo](evidence/NeuroNLP_Demo.mp4) |

All metrics refer to the documented splits. The later experimental 92.58% result reused reviewed test cases and is not represented as a fresh benchmark or deployed model. The [original audit](verification/audit.json) records the earlier independent runs and actual screen capture. The four-week index uses recorded evidence, not fabricated outputs.
