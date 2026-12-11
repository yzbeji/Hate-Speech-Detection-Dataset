"""Find evaluation comments that have a near-duplicate in train, and score models with and without them.

Similarity is the cosine of TF-IDF vectors over character 3-5-grams; a comment counts as a near-duplicate when its most
similar train comment reaches --threshold. Each model is a group of prediction files (its seeds), given as NAME=FILE,FILE.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

from sklearn.feature_extraction.text import TfidfVectorizer

from evaluate_llm_labels import macro_f1, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="NAME=FILE[,FILE...] scored on test with and without near-duplicates")
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()

    train = read_jsonl(Path("data/splits/train.jsonl"))
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(r["text"] for r in train)
    train_vectors = vectorizer.transform(r["text"] for r in train)
    kept = {}
    for split in ("dev", "test", "audit"):
        rows = read_jsonl(Path(f"data/splits/{split}.jsonl"))
        similarity = (vectorizer.transform(r["text"] for r in rows) @ train_vectors.T).max(axis=1).toarray().ravel()
        near = [r for r, s in zip(rows, similarity) if s >= args.threshold]
        long_ = sum(len(r["text"].split()) >= 5 for r in near)
        print(f"{split}: {len(near)} of {len(rows)} have a near-duplicate in train ({long_} with at least 5 words)")
        kept[split] = [r for r, s in zip(rows, similarity) if s < args.threshold]

    test = read_jsonl(Path("data/splits/test.jsonl"))
    for spec in args.models:
        name, files = spec.split("=", 1)
        runs = [{r["id"]: r["label"] for r in read_jsonl(Path(f))} for f in files.split(",")]
        score = lambda rows: mean(macro_f1([r["label"] for r in rows], [run[r["id"]] for r in rows]) for run in runs)  # noqa: E731
        print(f"{name}: test macro-F1 {score(test):.3f}, without near-duplicates {score(kept['test']):.3f}")


if __name__ == "__main__":
    main()
