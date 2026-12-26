"""Headless integration tests for the local Streamlit development server.

Only http://127.0.0.1:8513 is used. The real IMDb test never records a screen.
Recording mode runs separately and uses the public example CSV exclusively.
"""

import argparse
import csv
import io
import json
import math
import os
import time
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8513"


def visit(page):
    page.set_default_timeout(30000)
    page.goto(URL)
    page.get_by_role("tab", name="Single review").wait_for()
    expect(page.get_by_role("button", name="Analyze", exact=True)).to_be_enabled()


def button(page, name):
    return page.get_by_role("button", name=name, exact=True)


def tab(page, name):
    return page.get_by_role("tab", name=name, exact=True)


def download(page):
    with page.expect_download() as event:
        button(page, "Download results").click()
    item = event.value
    assert item.suggested_filename == "sentiment-results.csv"
    data = item.path().read_text(encoding="utf-8")
    item.delete()
    return list(csv.DictReader(io.StringIO(data)))


def check(page, imdb):
    from app import MAX_WORDS, get_model
    from neuronlp_data import load_split

    _, test = load_split(imdb)
    real = test.sample(n=20, random_state=42)
    payload = (
        real[["review"]]
        .rename(columns={"review": "text"})
        .assign(row=range(1, 21))[["row", "text"]]
    )
    raw = payload.to_csv(index=False).encode("utf8")
    proba = get_model().predict_proba(real.review)
    expected = ["Positive" if k else "Negative" for k in proba.argmax(axis=1)]
    visit(page)
    single = page.get_by_label("Movie or product review")
    for invalid in ("", "two words", "good " * (MAX_WORDS + 1)):
        single.fill(invalid)
        button(page, "Analyze").click()
        page.get_by_text("Enter 3 to 15,000 words", exact=False).wait_for()
        button(page, "Praise").click()
        expect(single).to_have_value(
            "The performances were brilliant, and the ending was unforgettable."
        )
        expect(page.get_by_text("Enter 3 to 15,000 words", exact=False)).to_have_count(
            0
        )
    button(page, "Analyze").click()
    page.get_by_text("Words and phrases influencing this result").wait_for()
    tab(page, "CSV batch").click()
    upload = page.locator("input[type=file]")

    def send(data):
        upload.set_input_files(
            {"name": "batch.csv", "mimeType": "text/csv", "buffer": data}
        )

    send(b"review\nOne,too many fields\n")
    page.get_by_text("does not match the header", exact=False).wait_for()
    send(b"review\nA fine movie here\n\nToo short\n")
    button(page, "Analyze CSV").click()
    page.get_by_text("Skipped 2 blank", exact=False).wait_for()
    assert [x["sentiment_label"] for x in download(page)][1:] == ["Skipped", "Skipped"]
    send(raw)
    pick = page.get_by_role("combobox")
    pick.wait_for()
    expect(button(page, "Download results")).to_have_count(0)
    pick.click()
    page.get_by_role("option", name="text", exact=True).click()
    button(page, "Analyze CSV").click()
    rows = download(page)
    assert len(rows) == 20 and [r["row"] for r in rows] == list(map(str, range(1, 21)))
    assert [r["sentiment_label"] for r in rows] == expected
    assert all(
        math.isclose(float(r["model_score"]), score, abs_tol=1e-12)
        for r, score in zip(rows, proba.max(axis=1))
    )
    pick.click()
    page.get_by_role("option", name="row", exact=True).click()
    expect(button(page, "Download results")).to_have_count(0)
    tab(page, "Compare models").click()
    comparison = page.get_by_label("Review for comparison")
    comparison.fill("The movie was excellent. " * 700)
    button(page, "Compare models").click()
    page.get_by_text("DistilBERT reads up to", exact=False).wait_for(timeout=120000)
    expect(page.get_by_text("Model score", exact=False)).to_have_count(2)
    assert "currently unavailable" not in page.locator("body").inner_text()
    return dict(
        backend="local Streamlit",
        sample="20 locked IMDb test reviews, sample seed 42",
        row_count=20,
        positive=expected.count("Positive"),
        negative=expected.count("Negative"),
        skipped=0,
        labels_matching_direct_model=20,
        scores_matching_within_1e_12=20,
        row_order_verified=True,
        rejected_single_word_counts=[0, 2, 15001],
        malformed_csv_rejected=True,
        blank_and_short_marked_skipped=True,
        text_column_selected=True,
        stale_download_cleared_on_file_and_column_changes=True,
        comparison_words=2800,
        comparison_real_outputs=2,
        private_text_recorded=False,
    )


def record(page, out):
    # Real-time capture. Recording starts with a new page after a separate warm-up run.
    visit(page)

    def hold(seconds):
        page.wait_for_timeout(seconds * 1000)

    def shot(name):
        page.screenshot(path=str(out / (name + ".png")))

    hold(1.5)
    field = page.get_by_label("Movie or product review")
    field.click()
    field.press_sequentially(
        "The visuals were impressive, but the story was painfully dull.", delay=71
    )
    hold(1.1)
    button(page, "Analyze").click()
    page.get_by_text("Words and phrases influencing this result").wait_for()
    hold(2.1)
    shot("NeuroNLP_Single")
    hold(4)
    tab(page, "CSV batch").click()
    hold(2.0)
    with page.expect_file_chooser() as pick:
        button(page, "Upload").click()
    pick.value.set_files(str(HERE / "example_reviews.csv"))
    button(page, "Analyze CSV").wait_for()
    hold(2.4)
    button(page, "Analyze CSV").click()
    button(page, "Download results").wait_for()
    hold(2.4)
    shot("NeuroNLP_CSV")
    hold(3.6)
    rows = download(page)
    assert len(rows) == 5 and all(
        r["sentiment_label"] in ("Negative", "Positive") for r in rows
    )
    hold(1.8)
    tab(page, "Compare models").click()
    hold(1.8)
    button(page, "Negation").click()
    expect(page.get_by_label("Review for comparison")).to_have_value(
        "This movie was not good at all."
    )
    hold(2.0)
    button(page, "Compare models").click()
    page.get_by_text("DistilBERT reads up to", exact=False).wait_for(timeout=120000)
    expect(page.get_by_text("Model score", exact=False)).to_have_count(2)
    assert "currently unavailable" not in page.locator("body").inner_text()
    hold(2.2)
    shot("NeuroNLP_Compare")
    hold(5)
    button(page, "Praise").click()
    hold(1.6)
    button(page, "Compare models").click()
    page.get_by_text("DistilBERT reads up to", exact=False).wait_for(timeout=120000)
    expect(page.get_by_text("Model score", exact=False)).to_have_count(2)
    assert "currently unavailable" not in page.locator("body").inner_text()
    hold(4.5)
    return {
        "public_demo_rows_downloaded": len(rows),
        "screenshots": 3,
        "examples_only": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--imdb", type=Path)
    group.add_argument("--record", type=Path)
    args = p.parse_args()
    with sync_playwright() as engine:
        launch = {}
        if os.environ.get("NEURONLP_HEADLESS_SHELL"):
            launch = {
                "executable_path": os.environ["NEURONLP_HEADLESS_SHELL"],
                "args": [
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--no-zygote",
                    "--single-process",
                ],
            }
        browser = engine.chromium.launch(headless=True, **launch)
        size = {"width": 1360, "height": 960}
        if args.record:
            args.record.mkdir(parents=True, exist_ok=False)
            preheat = browser.new_context(viewport=size)
            w = preheat.new_page()
            visit(w)
            tab(w, "Compare models").click()
            button(w, "Praise").click()
            expect(w.get_by_label("Review for comparison")).to_have_value(
                "The performances were brilliant, and the ending was unforgettable."
            )
            button(w, "Compare models").click()
            w.get_by_text("DistilBERT reads up to", exact=False).wait_for(
                timeout=120000
            )
            expect(w.get_by_text("Model score", exact=False)).to_have_count(2)
            preheat.close()
            browser.close()
            browser = engine.chromium.launch(headless=True, **launch)
            ctx = browser.new_context(
                viewport=size,
                accept_downloads=True,
                record_video_dir=str(args.record),
                record_video_size=size,
            )
            start = time.monotonic()
            page = ctx.new_page()
            result = record(page, args.record)
            ctx.close()
            result["wall_seconds"] = time.monotonic() - start
        else:
            ctx = browser.new_context(viewport=size, accept_downloads=True)
            result = check(ctx.new_page(), args.imdb)
            ctx.close()
        print(json.dumps(dict(result, chromium=browser.version), indent=2), flush=True)
        browser.close()
