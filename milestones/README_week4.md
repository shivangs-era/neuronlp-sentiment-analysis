# Week 4 · Classical model versus a pretrained transformer

**Goal:** compare the Week 2 model against DistilBERT fairly on a fixed sample of 300 held-out IMDb reviews, and demonstrate the comparison in the application.

[Executed comparison notebook](NeuroNLP_Week4_Comparison.ipynb) · [Benchmark source](week4.py) · [Recorded metrics](week4_metrics.json) · [Live app](https://neuronlp-shivang.streamlit.app/) · [Watch the capstone demo](evidence/NeuroNLP_Demo.mp4)

| Model | Correct / 300 | Accuracy | Macro F1 | Archived CPU ms/review |
|---|---:|---:|---:|---:|
| Selected classical classifier | 267 | 89.00% | 88.98% | 2.20 |
| DistilBERT (SST-2 checkpoint) | 256 | 85.33% | 85.32% | 608.91 |

![Accuracy and CPU inference time](charts/week4-comparison.svg)

The models use the same 300 examples. The trained classical model is faster here and scores 11 additional correct predictions, but the pretrained transformer was trained on a different task and truncates inputs at 512 tokens. The paired sample is small (exact McNemar p = 0.144), so the result does not establish universal architectural superiority. Hardware-dependent timing and independently recorded rerun results are in the notebook.

## Five student-provided review examples

[Actual DistilBERT predictions](verification/week4_personal_examples.json) are also displayed in the notebook. The pinned transformer got four of five intended sentiments right, but classified the mixed cinematography/weak-plot example as positive with a 99.77% score. This is a useful example of confidently wrong classification, not a population accuracy estimate.

## Application

![Compare two models side by side](evidence/NeuroNLP_Compare.png)

The application exposes an optional comparison tab, caches both pipelines, handles long inputs through truncation and retains a classical fallback if the transformer cannot load.

## Capstone recording

The [49.64-second actual screen recording](evidence/NeuroNLP_Demo.mp4) demonstrates a mixed review, CSV upload/results/download and side-by-side comparison. It uses public sample text, not private or copyrighted dataset excerpts. It is a silent continuous recording, with model weights preloaded to avoid waiting during the demo.

## Reproduce

The notebook executes in report mode by default using the actual archived evidence and the hash-checked saved classifier. To rerun the five transformer examples or the 300-review benchmark, install the pinned app dependencies and enable the corresponding notebook flag. The benchmark validates the original dataset checksum and saves fresh results separately.

See [full setup and validation](APP_README.md) and [audit evidence](verification/audit.json). The rating/context extension is exploratory and not part of the capstone comparison.

[Previous: Week 3](README_week3.md)
