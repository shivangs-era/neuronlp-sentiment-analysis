# NeuroNLP · Streamlit and the capstone

[Watch the live app recording](evidence/NeuroNLP_Demo.mp4) · [App code](app.py) · [Test evidence](verification/audit.json) · [Recorded benchmark](week4_metrics.json)

This local app uses the validation-selected Week 2 classifier. The rating-aware experiment stays separate. The single-review and comparison tabs include clickable examples prepared with AI assistance. The 49.64-second silent demo records a real Chromium session driven by an automated test. Both models were loaded before capture. The file is a continuous screen recording with real inference and a real download.

## Start locally

Use Python 3.12. Run these commands from `milestones/` in a virtual environment. For other platforms use [PyTorch’s installer](https://pytorch.org/get-started/locally/) to select a compatible build. The tested CPU wheel was 2.16.0+cpu.

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-app.txt
python week2_repro.py "/path/to/IMDB Dataset.csv" --out runs/week2
```

If you already have your own trusted Week 2 pipeline, skip training. Place it beside `app.py` as `sentiment_pipeline.joblib` or set `NEURONLP_MODEL` to its path. For the run just created, use one of the following commands.

| Environment | Command |
|---|---|
| PowerShell | `$env:NEURONLP_MODEL = (Resolve-Path ./runs/week2/sentiment_pipeline.joblib).Path` |
| Linux or macOS | `export NEURONLP_MODEL="$PWD/runs/week2/sentiment_pipeline.joblib"` |

Restart the server when changing model files. Deserializing an untrusted joblib can execute code. The interface accepts data CSVs only.

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8513 --global.developmentMode false
```

Open [the local app](http://127.0.0.1:8513/). DistilBERT uses the [pinned SST-2 checkpoint](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/tree/714eb0fa89d2f80546fda750413ed43d93601a13). Its first use needs a download unless cached. The app caches both pipelines. If the transformer fails to load, the classical prediction remains available.

## Week 3 · Review and batch analysis

[Week 3 report](README_week3.md) · [Week 3 demo excerpt](evidence/NeuroNLP_Week3_Demo.mp4)

Type a review or click an example. The result shows the chosen label and its uncalibrated score. The eight largest signed feature contributions show which recognized terms push the positive logit up or down. The plot omits other features and the intercept. The mixed example is negative because “dull” and “painfully” outweigh several positive cues.

![Single review and feature chart](evidence/NeuroNLP_Single.png)

Use [example_reviews.csv](example_reviews.csv) to try a batch. Select the review column, click **Analyze CSV**, inspect the counts, then download the results. The five public examples give two positive and three negative predictions. They are a demonstration, separate from the real-data test below.

![Example file, predictions, chart and download](evidence/NeuroNLP_CSV.png)

- Inputs have a 3–15,000 word range after cleaning and need three words with letters. Blank, short and invalid rows remain marked `Skipped` with empty scores. The single input also has a 2,097,152 character safety limit.
- CSVs must use UTF-8, a unique nonempty header, at most 2 MiB, 5,000 data rows and 100 columns. Quote fields with embedded commas. Rename any incoming `sentiment_label` or `model_score` columns. Bad row widths and malformed quoting produce errors.
- The export preserves order and leading zeros in the CSV text. Formula-like cells and headers get an apostrophe prefix. Import identifier fields as text in spreadsheets. Keep downloads private if they contain personal or third-party material.
- The real CSV test sampled 20 held-out IMDb rows with seed 42 and selected the second column. All 20 labels and scores matched direct model calls, in order. Nine were predicted positive and eleven negative. These are counts for this specific file. No review text was recorded.

## Week 4 · Classical model and transformer

[Week 4 report](README_week4.md) · [Executed comparison notebook](NeuroNLP_Week4_Comparison.ipynb)

![Live comparison on the negation example](evidence/NeuroNLP_Compare.png)

The app evaluates both models on the same input. The classical pipeline uses full text. DistilBERT uses up to 512 tokens including special tokens. Scores from these models have different calibration. A larger score alone is a poor reason to prefer one.

| Same 300 IMDb test rows | Correct | Accuracy | Macro F1 | Archived CPU ms/review | Audit CPU ms/review |
|---|---:|---:|---:|---:|---:|
| NB-weighted logistic regression | 267 | 89.00% | 88.98% | 2.20 | 0.71 |
| DistilBERT fine-tuned on SST-2 | 256 | 85.33% | 85.32% | 608.91 | 191.63 |

![Accuracy and inference speed in the archived run](charts/week4-comparison.svg)

The original script and the revised script reproduced the same sample order, accuracy, macro F1 and 47 disagreements. The audit column uses the first rerun of the original script. A second run of the revised script took 0.78 and 202.05 ms per review. Timing includes text processing and single-review prediction after one warm-up. It excludes model loading, UI work and downloads. The benchmark uses CPU and two Torch threads. Timing depends on hardware and concurrent work.

The test subset was sampled from the same 9,916 reviews with seed 42. Thirty-eight inputs exceeded 512 tokens. Of the 47 disagreements, 29 favored the classical model and 18 favored DistilBERT. The two-sided exact McNemar test gives p = 0.144. The models have different training data and input limits. This run cannot establish that one architecture is universally better. The full-test 91.74% and the subset 89.00% use different denominators.

## Verify the app

Run these commands from `milestones/` in a second terminal with the same environment and model path. The browser checks expect the running local server. Playwright is needed only for browser automation. The original IMDb CSV is required for the private check.

```bash
python -m unittest -v test_app
python week4.py "/path/to/IMDB Dataset.csv" --out runs/week4
python -m pip install playwright==1.62.0
python -m playwright install chromium ffmpeg
python check_browser.py --imdb "/path/to/IMDB Dataset.csv"
python check_browser.py --record runs/capture
```

The 14 app tests cover parsing, limits, invalid rows, spreadsheet escaping, feature contributions, example selection and isolation, a simulated offline failure, and a real long-input transformer prediction. A separate Chromium run exercised the actual upload and download, invalid input warnings and comparison with a 2,800-word input. Recording mode uses only public examples. It writes PNGs and a WebM video into a new folder. Optional conversion with FFmpeg keeps the original timeline.

```bash
ffmpeg -i "path/to/capture.webm" -an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart demo.mp4
```

## Optional embedding experiment

```bash
python extensions.py "/path/to/IMDB Dataset.csv" embeddings --out runs/embeddings.json
```

The [embedding experiment](verification/embeddings.json) fits two logistic regression heads on 1,200 development reviews and evaluates them on the same 300 validation reviews, using stratified subsamples with seed 23. One uses the frozen SST-2 encoder, mean pooling over nonpadding tokens, a 128-token limit and 768 normalized features. The other uses full-text TF-IDF unigrams and bigrams. Both use C=1. The embedding head got 255 correct (85.00%) and TF-IDF got 256 (85.33%). A one-review difference on this small validation subset gives little reason to change the app. These 300 validation examples are disjoint from the 300 capstone test reviews.
