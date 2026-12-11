"""Combine prediction files written by train_transformer.py.

Averages their class probabilities (an ensemble, e.g. of the seeds of one model). With --tune-thresholds, it also adds a
per-class offset to the log-probabilities, chosen to maximize macro-F1 on the validation rows (Opus labels); this moves
the decision toward a class without retraining. Writes a prediction file in the same format.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from evaluate_llm_labels import LABELS, macro_f1, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--tune-thresholds", action="store_true")
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    runs = [read_jsonl(path) for path in args.files]
    rows = runs[0]
    if any([r["id"] for r in run] != [r["id"] for r in rows] for run in runs):
        raise SystemExit("the files must have the same rows in the same order")
    probs = np.mean([[[r["probs"][label] for label in LABELS] for r in run] for run in runs], axis=0)
    gold = {r["id"]: r["label"] for name in ("train", "dev") for r in read_jsonl(args.splits / f"{name}.jsonl")}
    masks = {name: np.array([r["split"] == name for r in rows]) for name in ("validation", "dev")}

    def predict(offsets: np.ndarray) -> np.ndarray:
        return (np.log(probs + 1e-9) + offsets).argmax(1)

    def f1(offsets: np.ndarray, split: str) -> float:
        mask = masks[split]
        return macro_f1([gold[r["id"]] for r, m in zip(rows, mask) if m], [LABELS[i] for i in predict(offsets)[mask]])

    offsets = np.zeros(len(LABELS))
    print(f"averaged {len(runs)} file(s): validation macro-F1 {f1(offsets, 'validation'):.3f}   dev {f1(offsets, 'dev'):.3f}")
    if args.tune_thresholds:
        grid = np.round(np.arange(-1, 1.01, 0.1), 1)
        # only offsets relative to neutral matter, so neutral stays at 0
        offsets = max((np.array([0, o, h]) for o, h in itertools.product(grid, grid)), key=lambda x: f1(x, "validation"))
        print(f"offsets {dict(zip(LABELS, offsets))}: validation macro-F1 {f1(offsets, 'validation'):.3f}   "
              f"dev {f1(offsets, 'dev'):.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r, p, i in zip(rows, probs, predict(offsets)):
            f.write(json.dumps({"id": r["id"], "split": r["split"], "label": LABELS[i],
                                "probs": {label: round(float(x), 4) for label, x in zip(LABELS, p)}}) + "\n")
    print(f"{len(rows)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
