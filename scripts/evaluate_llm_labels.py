"""Compare model labels with the manual (reference) labels on the test split.

Reports accuracy, macro-F1, Cohen's kappa and a confusion matrix per model, plus agreement between models,
and writes the comments where any model disagrees with the reference to a JSONL file for adjudication.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

LABELS = ("neutral", "offensive", "hate_speech")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in LABELS) / n**2
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def f1_per_label(gold: list[str], pred: list[str]) -> dict[str, float]:
    scores = {}
    for label in LABELS:
        tp = sum(g == p == label for g, p in zip(gold, pred))
        fp = sum(p == label != g for g, p in zip(gold, pred))
        fn = sum(g == label != p for g, p in zip(gold, pred))
        scores[label] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return scores


def macro_f1(gold: list[str], pred: list[str]) -> float:
    scores = f1_per_label(gold, pred)
    return sum(scores.values()) / len(scores)


def confusion(gold: list[str], pred: list[str]) -> str:
    width = max(map(len, LABELS)) + 2
    lines = ["gold \\ pred".ljust(width) + "".join(label.rjust(width) for label in LABELS)]
    for g in LABELS:
        row = "".join(str(sum(x == g and y == p for x, y in zip(gold, pred))).rjust(width) for p in LABELS)
        lines.append(g.ljust(width) + row)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual", type=Path, default=Path("data/annotation/manual_labels.jsonl"),
                        help="reference labels: manual_labels.jsonl (its test split) or a file of data/splits/")
    parser.add_argument("--model", nargs=2, action="append", metavar=("NAME", "JSONL"), required=True,
                        help="model name and its labels file; repeat for each model")
    parser.add_argument("--disagreements", type=Path, default=Path("data/annotation/disagreements.jsonl"))
    args = parser.parse_args()

    # split files (data/splits/*.jsonl) have no "split" field: all their comments are the reference
    reference = {r["id"]: r for r in read_jsonl(args.manual) if r.get("split", "test") == "test"}
    predictions = {}
    for name, path in args.model:
        labels = {r["id"]: r["label"] for r in read_jsonl(Path(path))}
        missing = set(reference) - set(labels)
        if missing:
            raise SystemExit(f"{name}: {len(missing)} test comments have no label")
        predictions[name] = labels

    ids = sorted(reference)
    gold = [reference[i]["label"] for i in ids]
    print(f"Test comments: {len(ids)}  reference distribution: {dict(Counter(gold))}\n")
    for name, labels in predictions.items():
        pred = [labels[i] for i in ids]
        accuracy = sum(g == p for g, p in zip(gold, pred)) / len(ids)
        print(f"== {name}: accuracy {accuracy:.3f}  macro-F1 {macro_f1(gold, pred):.3f}  "
              f"kappa {cohen_kappa(gold, pred):.3f}")
        print("F1  " + "  ".join(f"{label} {f1:.3f}" for label, f1 in f1_per_label(gold, pred).items()))
        print(confusion(gold, pred) + "\n")

    names = list(predictions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pa, pb = [predictions[a][x] for x in ids], [predictions[b][x] for x in ids]
            agree = sum(x == y for x, y in zip(pa, pb)) / len(ids)
            print(f"{a} vs {b}: agreement {agree:.3f}  kappa {cohen_kappa(pa, pb):.3f}")

    rows = []
    for i in ids:
        model_labels = {name: labels[i] for name, labels in predictions.items()}
        if any(label != reference[i]["label"] for label in model_labels.values()):
            r = reference[i]
            rows.append({"id": i, "text": r["text"], "parent_text": r["parent_text"],
                         "manual": r["label"], **model_labels})
    with args.disagreements.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n{len(rows)} comments where a model disagrees with the reference -> {args.disagreements}")


if __name__ == "__main__":
    main()
