"""Baseline: TF-IDF + a linear classifier, trained on data/splits/train.jsonl.

Every variant (preprocessing, features, classifier) is scored by 5-fold cross-validation on train, grouped by post so
that a post's comments are never in training and validation at the same time; its hyperparameters are chosen inside
that cross-validation. Each variant is compared with the baseline fold by fold. The --final variant, retrained on
all of train, writes its predictions (label and class probabilities) for test and audit to --out.
The cross-validation scores measure agreement with the Opus labels of train, not with the human labels.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import partial
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer, strip_accents_unicode
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from evaluate_llm_labels import macro_f1, read_jsonl


def normalize(text: str, strip_diacritics: bool = False, squeeze: bool = False) -> str:
    text = text.lower()
    if strip_diacritics:  # ș -> s, ă -> a
        text = strip_accents_unicode(text)
    if squeeze:  # "proooost" -> "proost"
        text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return text


def features(words: bool = False, **normalization: bool) -> TfidfVectorizer | FeatureUnion:
    preprocess = partial(normalize, **normalization)
    # character n-grams cope with missing diacritics, typos and inflection better than whole words
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2,
                            preprocessor=preprocess)
    if not words:
        return chars
    words_ = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, preprocessor=preprocess)
    return FeatureUnion([("chars", chars), ("words", words_)])


LOGREG = (LogisticRegression(max_iter=2000), {"clf__alpha": [1, 0.3, 0.1, 0.03], "clf__class_weight": [None, "balanced"]})
SVM = (LinearSVC(), {"clf__C": [0.1, 0.3, 1, 3], "clf__class_weight": [None, "balanced"]})

VARIANTS = {
    "baseline": (features(), LOGREG),
    "no_diacritics": (features(strip_diacritics=True), LOGREG),
    "squeeze": (features(squeeze=True), LOGREG),
    "words": (features(words=True), LOGREG),
    "svm": (features(), SVM),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--final", choices=VARIANTS, default="baseline",
                        help="the variant whose predictions are written; it must give probabilities (not svm)")
    parser.add_argument("--out", type=Path, default=Path("results/predictions/tfidf.jsonl"))
    args = parser.parse_args()
    variants = ["baseline", *[v for v in args.variants if v != "baseline"]]
    if args.final not in variants:
        variants.append(args.final)
    train, dev, test, audit = (read_jsonl(args.splits / f"{name}.jsonl") for name in ("train", "dev", "test", "audit"))

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    searches, folds = {}, {}
    for name in variants:
        feats, (clf, grid) = VARIANTS[name]
        search = GridSearchCV(Pipeline([("features", feats), ("clf", clf)]), grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        search.fit([r["text"] for r in train], [r["label"] for r in train], groups=[r["post_hash"] for r in train])
        # the folds are the same for every variant (fixed seed), so the differences can be paired fold by fold
        folds[name] = [search.cv_results_[f"split{i}_test_score"][search.best_index_] for i in range(cv.n_splits)]
        gains = [a - b for a, b in zip(folds[name], folds["baseline"])]
        dev_score = macro_f1([r["label"] for r in dev], list(search.predict([r["text"] for r in dev])))
        print(f"{name:14} CV macro-F1 {search.best_score_:.3f}   vs baseline {sum(gains) / len(gains):+.3f} "
              f"(better in {sum(g > 0 for g in gains)}/{len(gains)} folds)   dev {dev_score:.3f}   {search.best_params_}")
        searches[name] = search

    model = searches[args.final].best_estimator_
    if not hasattr(model, "predict_proba"):
        raise SystemExit(f"{args.final} gives no probabilities: choose another --final")

    from train_transformer import robustness_sets  # here: the CV workers re-import this file and need no torch

    rows = test + audit + [r for rows in robustness_sets(test).values() for r in rows]
    probs = model.predict_proba([r["text"] for r in rows])
    labels = [str(c) for c in model.classes_]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r, p in zip(rows, probs):
            f.write(json.dumps({"id": r["id"], "label": labels[p.argmax()],
                                "probs": {label: round(float(x), 4) for label, x in zip(labels, p)}}) + "\n")
    print(f"{len(rows)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
