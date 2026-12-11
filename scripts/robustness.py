"""Robustness of the models: the test comments without diacritics, and the trap sentences of data/robustness/traps.jsonl.

The predictions come from train_transformer.py / train_tfidf.py, which also predict both robustness sets (ids ending in
_nodiacritics, and trap_XX). Each model is NAME=FILE[,FILE...] (the seeds of one run; scores are averaged over them):

  python scripts/robustness.py tfidf=results/predictions/tfidf.jsonl opus=data/robustness/traps_opus.jsonl

Prints, per model: test macro-F1 with and without diacritics, on all test comments and on those that have diacritics
(the only ones that change), then the share of trap sentences labeled as expected, per category.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from sklearn.feature_extraction.text import strip_accents_unicode

from evaluate_llm_labels import macro_f1, read_jsonl


def main() -> None:
    if len(sys.argv) < 2 or any("=" not in a for a in sys.argv[1:]):
        raise SystemExit(__doc__)
    test = read_jsonl(Path("data/splits/test.jsonl"))
    accented = [r for r in test if strip_accents_unicode(r["text"]) != r["text"]]
    traps = read_jsonl(Path("data/robustness/traps.jsonl"))
    categories = list(dict.fromkeys(r["category"] for r in traps))

    def f1(runs: list[dict], rows: list[dict], suffix: str = "") -> float | None:
        if not all(r["id"] + suffix in run for run in runs for r in rows):
            return None
        return mean(macro_f1([r["label"] for r in rows], [run[r["id"] + suffix] for r in rows]) for run in runs)

    show = lambda x: "   —  " if x is None else f"{x:6.3f}"  # noqa: E731
    print(f"{len(accented)} of {len(test)} test comments have diacritics\n")
    print(f"{'model':28}{'test':>7}{'no diac.':>9}{'change':>8}   {'accented':>8}{'no diac.':>9}{'change':>8}   traps")
    per_category = {}
    for spec in sys.argv[1:]:
        name, files = spec.split("=", 1)
        runs = [{r["id"]: r["label"] for r in read_jsonl(Path(f))} for f in files.split(",")]
        scores = [f1(runs, test), f1(runs, test, "_nodiacritics"), f1(runs, accented), f1(runs, accented, "_nodiacritics")]
        change = [None if None in (a, b) else b - a for a, b in (scores[:2], scores[2:])]
        hits = defaultdict(list)
        for run in runs:
            for r in traps:
                if r["id"] in run:
                    hits[r["category"]].append(run[r["id"]] == r["label"])
        trap_score = mean(h for v in hits.values() for h in v) if hits else None
        per_category[name] = {c: mean(v) for c, v in hits.items()}
        print(f"{name:28}{show(scores[0])}{show(scores[1]):>9}{show(change[0]):>8}   "
              f"{show(scores[2]):>8}{show(scores[3]):>9}{show(change[1]):>8}   {show(trap_score)}")

    print(f"\ntraps labeled as expected, per category\n{'category':24}{'expected':>12}"
          + "".join(f"{n[:12]:>13}" for n in per_category))
    for c in categories:
        expected = {r["label"] for r in traps if r["category"] == c}
        print(f"{c:24}{expected.pop() if len(expected) == 1 else 'mixed':>12}" + "".join(
            f"{per_category[n][c]:>13.0%}" if c in per_category[n] else f"{'—':>13}" for n in per_category))


if __name__ == "__main__":
    main()
