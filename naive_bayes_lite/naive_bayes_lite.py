import numpy as np
from collections import Counter


def tokenize(text):
    return [w for w in "".join(c.lower() if c.isalnum() else " " for c in text).split() if w]


def fit(documents, labels):
    classes = sorted(set(labels))
    counts = {c: Counter() for c in classes}
    totals = Counter()
    for doc, label in zip(documents, labels):
        counts[label].update(tokenize(doc))
        totals[label] += len(tokenize(doc))
    vocab = set().union(*[set(c) for c in counts.values()])
    return {"classes": classes, "counts": counts, "totals": totals, "vocab": vocab}


def predict(document, model, alpha=1.0):
    tokens = tokenize(document)
    v = max(len(model["vocab"]), 1)
    scores = {}
    for c in model["classes"]:
        total = model["totals"][c] + alpha * v
        scores[c] = sum(np.log((model["counts"][c][t] + alpha) / total) for t in tokens)
    return max(scores, key=scores.get)
