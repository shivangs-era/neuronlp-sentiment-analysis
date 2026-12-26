"""Edge-case tests and Streamlit entry-point smoke test."""
import io, unittest
from unittest.mock import patch
from pathlib import Path
import pandas as pd
from app import analyze_csv, batch_predictions, valid_text, classify, evidence, get_model

class AppTests(unittest.TestCase):
    def test_input_validation(self):
        for bad in ['', 'two words','  ',None,'a '*15001]: self.assertFalse(valid_text(bad))
        self.assertTrue(valid_text('A very good movie'))
    def test_bad_uploads(self):
        for data,name in [(b'','yes.csv'),(b'review\n','empty.csv'),(b'hello','text.txt'),(b'\xff','bad.csv')]:
            with self.assertRaises(ValueError): analyze_csv(data,name)
    def test_batch(self):
        df=analyze_csv(b'review\nA good film with excellent acting\n""\nA very boring movie\n','reviews.csv')
        out=batch_predictions(get_model(),df,'review'); self.assertEqual(len(out),3);self.assertEqual(out.sentiment_label.iloc[1],'Skipped')
        self.assertIn(out.sentiment_label.iloc[0],{'Positive','Negative'});self.assertGreaterEqual(out.model_score.iloc[0],.5)
    def test_feature_evidence(self):
        self.assertGreater(len(evidence(get_model(),'A very good movie with excellent acting')),0)
    def test_streamlit_entrypoint(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(Path(__file__).parent/'app.py'),default_timeout=30).run()
        self.assertFalse(at.exception)
        at.button(key='single-analyze').click().run();self.assertTrue(at.warning)
        at.text_area(key='single-review').set_value('The performances were brilliant and the ending was unforgettable.').run()
        at.button(key='single-analyze').click().run();self.assertFalse(at.exception);self.assertTrue(at.success or at.error)

    def test_compare_real_transformer(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(Path(__file__).parent/'app.py'),default_timeout=90).run()
        at.text_area(key='compare-review').set_value('The movie was excellent. '*700).run()
        at.button(key='compare-analyze').click().run(timeout=90)
        self.assertFalse(at.exception)
        self.assertTrue(any('Positive' in t.value for t in at.success))
        self.assertFalse(any('unavailable' in t.value.lower() for t in at.warning))
        self.assertEqual(len(at.success)+len(at.error),2)

if __name__=='__main__': unittest.main()
