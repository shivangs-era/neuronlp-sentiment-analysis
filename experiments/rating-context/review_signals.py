"""Extract ratings before punctuation removal and local opinion signals from review text."""
import re
import numpy as np
from neuronlp_data import clean_text

_NUM = r'(?:10(?:\.0+)?|[0-9](?:\.\d+)?)'
_SPELLED = 'zero one two three four five six seven eight nine ten'.split()
_WORDS = '|'.join(_SPELLED)
# The slash path is numerical. Avoid matching a component of a date or a longer fraction.
_RATING = re.compile(
    rf'(?<![\w./+\-])(?:(?P<num>{_NUM})\s*/\s*(?P<den>10|5|4)'
    rf'|(?P<wnum>{_NUM}|{_WORDS})\s+(?:stars?\s+)?out\s+of\s+(?P<wden>10|5|4|ten|five|four))'
    r'(?!\w|\.\d|\s*[/\-]\s*\d)', re.I)
# These markers often precede a new claim. A concessive like "although" can reverse that order.
_PIVOT = re.compile(r'\b(?:but|however|nevertheless|nonetheless|and yet|on the other hand|unfortunately)\b')
_SUMMARY = re.compile(r'\b(?:overall|on the whole|all in all|in conclusion|ultimately|bottom line|in short|to sum up|final verdict|at the end of the day)\b')
_END = re.compile(r'(?:[.!?]+(?=\s|$)|<br\s*/?>|[\n\r]+)', re.I)
_POS = re.compile(r'\b(?:good|great|wonderful|amazing|enjoy\w*|excellent|beautiful\w*|fantastic|perfect\w*|love[ds]?|superb|impressive|brilliant\w*|funny|entertaining|liked|recommend\w*|charming|best|delightful)\b')
_NEG = re.compile(r'\b(?:bad|awful|boring|hate[ds]?|worst|poor\w*|disappoint\w*|terrible|unfortunately|dull|waste\w*|horrible|annoying|stupid|pointless|weak|unwatchable|dislike\w*|fails?|ridiculous|mediocre|forgettable|painful\w*|lame|unconvincing|tedious|rubbish)\b')

def _num(s):
    return float(_SPELLED.index(s.lower())) if s.isalpha() else float(s)

def ratings(text):
    """Return valid explicit scores rescaled to ten, preserving order and decimals."""
    vals = []
    for m in _RATING.finditer(text):
        n, d = _num(m['num'] or m['wnum']), _num(m['den'] or m['wden'])
        if n > d:
            continue
        if d == 4 and m['den'] and not re.match(r'\s*(?:stars?|points?)\b',text[m.end():],re.I):
            continue   # an isolated 3/4 is usually a fraction
        vals.append(round(10 * n / d, 6))
    return vals

RATING_FEATURES = ['Explicit rating', 'Rating (scaled)', 'Several ratings', 'Ratings disagree']

def rating_features(vals):
    """Use a single increasing score instead of independent, competing rating bins."""
    if not vals:
        return [0.] * len(RATING_FEATURES)
    strength = np.tanh((vals[-1]-5.5)/1.5)
    return [1., strength, float(len(vals)>1), float(min(vals)<=4 and max(vals)>=7)]

def mixed_proxy(text):
    """Fixed diagnostic subset, independent of sentiment labels and fitted models."""
    for m in _PIVOT.finditer(text):
        left, right = text[max(0,m.start()-180):m.start()], text[m.end():m.end()+180]
        if (_POS.search(left) and _NEG.search(right)) or (_NEG.search(left) and _POS.search(right)):
            return True
    return False

def fragments(raw, clean):
    words = clean.split()
    parts = [s.strip() for s in _END.split(raw) if s.strip()]
    last = ' '.join(parts[-2:]) if parts else ''
    # A punctuation-free paragraph could span the entire review.
    last = ' '.join(last.split()[-65:])
    opening, closing = ' '.join(words[:36]), ' '.join(words[-42:])
    turns = list(_PIVOT.finditer(clean))
    pre = post = ''
    if turns:
        at = turns[-1]
        pre = ' '.join(clean[:at.start()].split()[-22:])
        post = ' '.join(clean[at.end():].split()[:28])
    markers = list(_SUMMARY.finditer(clean))
    verdict = ' '.join(clean[markers[-1].end():].split()[:42]) if markers else ''
    return opening, closing, last, pre, post, verdict

SEGMENTS = ['Opening words', 'Closing words', 'Last sentences', 'Before contrast',
            'After contrast', 'Explicit conclusion']
def features(scorer, texts, extended=True, context=True):
    """All features are computed from the input text and fitted weights only."""
    texts = list(texts)
    vec = scorer.vectorizer
    x = vec.transform(texts)
    cols = {'Whole review':scorer.score(x)}
    if extended:
        cols['Normalized word score'] = scorer.normalized_score(x)
    rr = np.array([rating_features(ratings(t)) for t in texts], dtype=float)
    cols.update(zip(RATING_FEATURES,rr.T))
    if not context:
        return cols
    cleaned = [clean_text(t) for t in texts]
    pieces = [fragments(t,c) for t,c in zip(texts,cleaned)]
    for tag, snippets in zip(SEGMENTS,zip(*pieces)):
        partial = vec.transform(snippets)
        # Zero evidence from empty or unknown snippets. No repeated full-document intercept.
        cols[tag] = np.asarray(partial @ scorer.weights).ravel()
        if extended:
            cols[tag+' (normalized)'] = np.asarray(
                scorer.idf.transform(partial) @ scorer.normalized_weights).ravel()
    return cols
