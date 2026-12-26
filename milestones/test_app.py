"""Edge-case tests and Streamlit entry-point smoke test."""

import csv
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from app import (
    EXAMPLES,
    MAX_BYTES,
    MAX_WORDS,
    analyze_csv,
    batch_predictions,
    download_csv,
    evidence,
    get_model,
    valid_text,
)


class AppTests(unittest.TestCase):
    def test_input_validation(self):
        for bad in ["", "two words", "  ", None, "a " * 15001]:
            self.assertFalse(valid_text(bad))
        self.assertTrue(valid_text("A very good movie"))

    def test_bad_uploads(self):
        for data, name in [
            (b"", "yes.csv"),
            (b"review\n", "empty.csv"),
            (b"hello", "text.txt"),
            (b"\xff", "bad.csv"),
        ]:
            with self.assertRaises(ValueError):
                analyze_csv(data, name)

    def test_batch(self):
        df = analyze_csv(
            b'review\nA good film with excellent acting\n""\nA very boring movie\n',
            "reviews.csv",
        )
        out = batch_predictions(get_model(), df, "review")
        self.assertEqual(len(out), 3)
        self.assertEqual(out.sentiment_label.iloc[1], "Skipped")
        self.assertIn(out.sentiment_label.iloc[0], {"Positive", "Negative"})
        self.assertGreaterEqual(out.model_score.iloc[0], 0.5)

    def test_feature_evidence(self):
        self.assertGreater(
            len(evidence(get_model(), "A very good movie with excellent acting")), 0
        )

    def test_streamlit_entrypoint(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(Path(__file__).parent / "app.py"), default_timeout=30
        ).run()
        self.assertFalse(at.exception)
        at.button(key="single-analyze").click().run()
        self.assertTrue(at.warning)
        at.text_area(key="single-review").set_value(
            "The performances were brilliant and the ending was unforgettable."
        ).run()
        at.button(key="single-analyze").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.success or at.error)

    def test_compare_real_transformer(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(Path(__file__).parent / "app.py"), default_timeout=90
        ).run()
        at.text_area(key="compare-review").set_value(
            "The movie was excellent. " * 700
        ).run()
        at.button(key="compare-analyze").click().run(timeout=90)
        self.assertFalse(at.exception)
        self.assertTrue(any("Positive" in t.value for t in at.success))
        self.assertFalse(any("unavailable" in t.value.lower() for t in at.warning))
        self.assertEqual(len(at.success) + len(at.error), 2)

    def test_csv_records_preserved(self):
        df = analyze_csv(
            b'\xef\xbb\xbfid,review\r\n001,"A good film, overall"\r\n\r\n003,"One\nmore good movie"\r\n',
            "words.CSV",
        )
        result = batch_predictions(get_model(), df, "review")
        self.assertEqual(result.id.tolist(), ["001", "", "003"])
        self.assertEqual(result.review.iloc[2], "One\nmore good movie")
        self.assertEqual(result.sentiment_label.iloc[1], "Skipped")
        self.assertTrue(np.isnan(result.model_score.iloc[1]))
        self.assertEqual(result.review.iloc[0], "A good film, overall")

    def test_reject_bad_row_width_and_headers(self):
        for data in [
            b"review\nA great film, really\n",
            b"id,review\n12\n",
            b"bad,bad\n1,2\n",
            b",review\n1,2\n",
            b'review\n"unclosed',
            b"review\nabc\x00def",
            b"sentiment_label\nNice film to see\n",
            b"review,model_score\ntext,12\n",
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                analyze_csv(data, "words.csv")

    def test_bounds(self):
        self.assertFalse(valid_text("123 456 789"))
        self.assertFalse(valid_text("... ... !!!"))
        self.assertTrue(valid_text("good " * MAX_WORDS))
        self.assertFalse(valid_text("good " * (MAX_WORDS + 1)))
        for data in [
            b"a" * (MAX_BYTES + 1),
            b"review\n" + b"good movie indeed\n" * 5001,
        ]:
            with self.assertRaises(ValueError):
                analyze_csv(data, "data.csv")
        self.assertEqual(
            len(analyze_csv(b"review\n" + b"good movie indeed\n" * 5000, "data.csv")),
            5000,
        )

    def test_download_sanitizes_headers_and_cells(self):
        df = analyze_csv(
            b'=code,review\n001," +1 value here"\n=1,"@title is here"\n002,"\t=1"\n',
            "data.csv",
        )
        out = batch_predictions(get_model(), df, "review")
        rows = list(csv.reader(io.StringIO(download_csv(out).decode())))
        self.assertEqual(rows[0][0], "'=code")
        self.assertEqual(rows[1][0], "001")
        self.assertTrue(
            all(
                cell.startswith("'")
                for cell in [rows[1][1], rows[2][0], rows[2][1], rows[3][1]]
            )
        )
        self.assertEqual(rows[3][-2:], ["Skipped", ""])
        self.assertEqual(df.review.iloc[0], " +1 value here")

    def test_example_replacement_and_isolation(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(Path(__file__).parent / "app.py"), default_timeout=30
        ).run()
        for choice in ["Praise", "Mixed opinion", "Negation"]:
            at.button(key="single-" + choice).click().run()
            self.assertEqual(at.text_area(key="single-review").value, EXAMPLES[choice])
        at.button(key="compare-Praise").click().run()
        self.assertEqual(at.text_area(key="compare-review").value, EXAMPLES["Praise"])
        self.assertEqual(at.text_area(key="single-review").value, EXAMPLES["Negation"])
        self.assertFalse(at.exception)

    def test_all_invalid_rows(self):
        df = analyze_csv(b'review\n""\ntwo words\n???\n', "data.csv")
        out = batch_predictions(get_model(), df, "review")
        self.assertEqual(out.sentiment_label.tolist(), ["Skipped"] * 3)
        self.assertTrue(out.model_score.isna().all())

    def test_feature_sum_matches_logit(self):
        model = get_model()
        text = "not good"
        frame = evidence(model, text)
        self.assertLess(len(frame), 8)
        self.assertAlmostEqual(
            frame.Contribution.sum() + model.steps[-1][1].intercept_[0],
            model.decision_function([text])[0],
        )

    def test_compare_validates_and_falls_back(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(
            str(Path(__file__).parent / "app.py"), default_timeout=30
        ).run()
        at.text_area(key="compare-review").set_value("two words").run()
        at.button(key="compare-analyze").click().run()
        self.assertTrue(at.warning)
        with patch("transformers.pipeline", side_effect=OSError("offline")):
            at.button(key="compare-Mixed opinion").click().run()
            # Clear the shared resource cache to exercise the cold offline path.
            from streamlit import cache_resource

            cache_resource.clear()
            at.button(key="compare-analyze").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.success) + len(at.error), 1)
            self.assertTrue(any("unavailable" in t.value for t in at.warning))
            cache_resource.clear()


if __name__ == "__main__":
    unittest.main()
