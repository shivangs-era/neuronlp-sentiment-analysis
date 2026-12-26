# NeuroNLP sentiment studio — app review copy

A locally runnable, AI-assisted development reference using the validation-selected classical sentiment pipeline and a pretrained DistilBERT SST-2 comparison model. Shivang supplied five original test reviews and is reviewing the evaluation.

## Start locally

Use Python 3.12 and a virtual environment. Install `requirements-app.txt` and CPU-only PyTorch (we tested 2.16.0+cpu), following the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). Train the model first with `python week2_repro.py /path/to/IMDB-Dataset.csv` (use your actual CSV path). The app loads the locally generated `sentiment_pipeline.joblib`; model weights, raw reviews and credentials are deliberately not committed. Then run:

```bash
python -m streamlit run app.py --global.developmentMode false
```

Single review: choose an example or write a review; click Analyze. The model score describes the classifier's output, not a guaranteed confidence of correctness. The feature chart displays effective signed weights times the observed feature values.

CSV batch: upload a CSV with a header, select a text column, analyze rows, inspect the sentiment chart and download results. The example CSV contains the five original sentences Shivang provided. The actual 20-row test used privately sampled held-out IMDb reviews; raw reviews are not distributed here. Blank, short, overlong or non-string inputs are skipped; malformed, empty and oversized uploads are rejected. Formula-like output values are escaped for spreadsheet safety.

Compare models: enter the same review to see classical and DistilBERT results side by side. The first transformer run downloads the Apache-2.0 checkpoint (~256 MB); it is cached afterward. Transformer input is truncated to 512 tokens. The SST-2 checkpoint was fine-tuned on a separate sentiment dataset and may not generalize to long IMDb reviews. Both model scores are uncalibrated.

## Verify

```bash
python -m unittest -v test_app
```

`week4.py /path/to/IMDB\ Dataset.csv` evaluates both models on the same fixed 300-review sample of the original deduplicated held-out set, recording accuracy, macro F1, average single-review prediction time on CPU after a warmup, and disagreements. `week2_repro.py` recreates the training pipeline. Model weights are not included for the pretrained transformer; download from [its model card](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english).

This is a learning project, not a production-grade guarantee or suitability for sensitive decisions. Future improvements include testing sarcasm and distribution shift, calibration, validation with user-supplied data, and configurable batch limits.

## Verified capstone benchmark (fixed sample of 300 reviews)

| Model | Accuracy | Macro F1 | ms/review |
|---|---:|---:|---:|
| Classical NB-weighted unigram/bigram LR | 89.00% | 88.98% | 2.20 |
| DistilBERT SST-2 | 85.33% | 85.32% | 608.91 |

The classical model scored about 277 times faster in this particular CPU test and correctly classified more reviews. The full Week 2 held-out dataset accuracy is 91.74%; the 300-review subset differs. The transformer was evaluated only as a pretrained checkpoint; its short-text fine-tuning and 512-token truncation can affect long reviews. Timing varies across devices and is not a production latency guarantee. Differences are sample-specific, not a universal claim about transformers.

![Accuracy/latency comparison](charts/week4-comparison.svg)

## Verification completed

Six automated tests passed, including the real transformer comparison mode with a deliberately long review that requires truncation. A local `streamlit run` server returned HTTP health `ok` and served the app entry point. Batch processing success on 20 real held-out reviews: 11 positive predictions and 9 negative predictions (prediction counts, not accuracy). No public deployment or video recording has yet been made. Run and review the actual interface, then record a 45–60-second screen capture of single-review mode, CSV upload, and model comparison for the milestone.
