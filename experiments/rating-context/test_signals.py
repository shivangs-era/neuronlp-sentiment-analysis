"""Small regression checks for the rating and contrast feature extraction."""
import unittest
from sklearn.feature_extraction.text import CountVectorizer
from neuronlp_data import clean_text
from review_signals import ratings, rating_features, mixed_proxy, fragments

class ReviewSignalsTests(unittest.TestCase):
    def test_preserve_scores_before_cleaning(self):
        analyzer = CountVectorizer(preprocessor=clean_text).build_analyzer()
        self.assertEqual(analyzer('3/10'), analyzer('9/10'))
        self.assertEqual(ratings('3/10'), [3.])
        self.assertEqual(ratings('9/10'), [9.])

    def test_normalize_numeric_and_written_ratings(self):
        self.assertEqual(ratings('3.5/5 stars'), [7.])
        self.assertEqual(ratings('nine out of ten'), [9.])
        self.assertEqual(ratings('3/4 stars'), [7.5])

    def test_ignore_dates_and_invalid_scores(self):
        self.assertEqual(ratings('2026/3/10'), [])
        self.assertEqual(ratings('11/10'), [])
        self.assertEqual(ratings('3/4 of a cup'), [])

    def test_monotonic_and_missing_rating_features(self):
        values = [rating_features([i])[1] for i in range(11)]
        self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
        self.assertEqual(rating_features([]), [0., 0., 0., 0.])
        self.assertEqual(rating_features([3., 9.])[2:], [1., 1.])

    def test_contrast_and_conclusion(self):
        raw = 'The acting was great, but the story was boring. Overall, skip it.'
        clean = clean_text(raw)
        self.assertTrue(mixed_proxy(clean))
        snippets = fragments(raw, clean)
        self.assertIn('acting', snippets[3])
        self.assertIn('story', snippets[4])
        self.assertEqual(snippets[5], 'skip it')

if __name__ == '__main__':
    unittest.main()
