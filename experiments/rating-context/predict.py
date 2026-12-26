"""Offline inference with the captured 92.58% classifier."""
from argparse import ArgumentParser
from pathlib import Path
import json
import joblib
from neuronlp_data import clean_text
from review_signals import mixed_proxy, ratings

ROOT = Path(__file__).resolve().parent

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('text', nargs='?', help='A review. If omitted, type it at the prompt.')
    parser.add_argument('--explain', action='store_true')
    args = parser.parse_args()
    text = args.text if args.text is not None else input('Review > ')
    if not clean_text(text):
        parser.error('Supply a nonempty review.')
    model = joblib.load(ROOT / 'models/context_sentiment.joblib')
    p = model.predict_proba([text])[0]
    result = {'sentiment': 'positive' if p[1] > p[0] else 'negative',
              'positive_score': round(float(p[1]), 6),
              'ratings_out_of_10': ratings(text),
              'mixed_language_rule': mixed_proxy(clean_text(text))}
    if args.explain:
        result['intercept'] = float(model.head.intercept_[0])
        result['signed_logit_contributions'] = model.explain(text)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
