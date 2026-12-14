import re

import pandas as pd


def clean_text(text: str) -> str:
    """stessa pulizia del notebook 03 (clean_text_simple): minuscole, niente html, link e simboli."""
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def analyze_sentiment(models: dict, text: str) -> dict:
    """probabilità che la recensione sia positiva, i 10 termini che pesano di più e le parole sconosciute.
    """
    clf, vec = models["sentiment"], models["tfidf"]
    cleaned = clean_text(text)
    if clf is None or vec is None:
        pos = {"delicious", "great", "fresh", "exceptional", "loved", "amazing", "friendly", "best", "good"}
        neg = {"worst", "cold", "rude", "slow", "horrible", "bad", "terrible", "waited", "disgusting"}
        toks = set(cleaned.split())
        p, n = len(toks & pos), len(toks & neg)
        return {"prob": (p + 1) / (p + n + 2), "terms": pd.DataFrame(), "model": False}
    x = vec.transform([cleaned])
    prob = float(clf.predict_proba(x)[0][list(clf.classes_).index(1)])
    coo = x.tocoo()
    names = vec.get_feature_names_out()
    contrib = pd.DataFrame({"term": names[coo.col], "w": coo.data * clf.coef_[0][coo.col]})
    contrib = contrib.reindex(contrib["w"].abs().sort_values(ascending=False).index).head(10)
    stop = vec.get_stop_words() or set()
    unknown = list(dict.fromkeys(w for w in cleaned.split() if w not in vec.vocabulary_ and w not in stop))
    return {"prob": prob, "terms": contrib.sort_values("w"), "model": True, "unknown": unknown}
