"""Non-neural / trivial baselines: majority, keyword rules, TF-IDF + LinearSVC, TF-IDF + MLP."""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

from config import NUM_LABELS, SEED

# Hand-written surface cues, one list per label (LexGLUE order).
KEYWORDS = {
    0: [r"\bliab(le|ility)\b", r"\bdamages\b", r"\bin no event\b", r"\bas is\b", r"\bwarrant(y|ies)\b"],
    1: [r"\bterminat\w*\b", r"\bsuspend\w*\b", r"\bdeactivat\w*\b", r"\b(close|disable)\w* (your )?account\b"],
    2: [r"\b(modify|change|amend|update|revise)\w* (these|this|the) (terms|agreement)\b",
        r"\bat any time\b", r"\bfrom time to time\b"],
    3: [r"\bremove\w*\b", r"\bdelete\w*\b", r"\brefuse to (post|display)\b", r"\bsole discretion\b"],
    4: [r"\bby (using|accessing|visiting|registering)\b", r"\bcontinu\w+ (to )?us\w+\b",
        r"\buse of (the|our) (service|site|website)s? (constitutes|signifies)\b"],
    5: [r"\bgoverned by\b", r"\blaws? of the state of\b", r"\bconstrued in accordance with\b"],
    6: [r"\bjurisdiction\b", r"\bvenue\b", r"\bcourts? (located )?in\b"],
    7: [r"\barbitrat\w*\b", r"\bclass action\b", r"\bdispute resolution\b"],
}
_RX = {j: [re.compile(p, re.I) for p in ps] for j, ps in KEYWORDS.items()}


def keyword_predict(texts: list[str]) -> np.ndarray:
    P = np.zeros((len(texts), NUM_LABELS), dtype=int)
    for i, t in enumerate(texts):
        for j, rxs in _RX.items():
            if any(r.search(t) for r in rxs):
                P[i, j] = 1
    return P


def majority_predict(texts: list[str]) -> np.ndarray:
    return np.zeros((len(texts), NUM_LABELS), dtype=int)


def _vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)


def tfidf_svm(train_texts, Y_train):
    vec = _vectorizer()
    X = vec.fit_transform(train_texts)
    clf = OneVsRestClassifier(LinearSVC(C=1.0, class_weight="balanced", random_state=SEED))
    clf.fit(X, Y_train)

    def score(texts):  # map SVM margins to (0,1) so thresholds work like probabilities
        return 1 / (1 + np.exp(-clf.decision_function(vec.transform(texts))))
    return score


def tfidf_mlp(train_texts, Y_train):
    vec = _vectorizer()
    X = vec.fit_transform(train_texts)
    clf = MLPClassifier(hidden_layer_sizes=(128,), max_iter=25, early_stopping=True,
                        validation_fraction=0.1, random_state=SEED)
    clf.fit(X, Y_train)
    return lambda texts: clf.predict_proba(vec.transform(texts))
