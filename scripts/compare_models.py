"""Compare two models on a split of data/splits with a paired bootstrap.

Each model is one or more prediction files (e.g. the seeds of one run); its score is the mean macro-F1 over them.
The comments are resampled with replacement and both models are scored on the same sample, many times. The script
prints both scores and the 95% interval of their difference: if it contains 0, the data cannot tell the models apart.

--reweight (test only): the test set over-represents comments with group mentions or insults (it was sampled by
keyword strata, scripts/select_manual_sample.py). Each comment is drawn with a weight equal to how common its stratum is
in the whole dataset divided by how common it is in test, which estimates the scores on the real distribution.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from evaluate_llm_labels import macro_f1, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", nargs="+", type=Path, required=True, help="prediction files of model A")
    parser.add_argument("--b", nargs="+", type=Path, required=True, help="prediction files of model B")
    parser.add_argument("--split", default="test", choices=["dev", "test", "audit"])
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--reweight", action="store_true", help="estimate on the real distribution (test only)")
    args = parser.parse_args()
    if args.reweight and args.split != "test":
        parser.error("--reweight applies to test: dev and audit are not sampled by strata")

    reference = read_jsonl(Path(f"data/splits/{args.split}.jsonl"))
    load = lambda paths: [{r["id"]: r["label"] for r in read_jsonl(p)} for p in paths]  # noqa: E731
    a, b = load(args.a), load(args.b)

    def score(runs: list[dict], rows: list[dict]) -> float:
        gold = [r["label"] for r in rows]
        return mean(macro_f1(gold, [run[r["id"]] for r in rows]) for run in runs)

    weights = None
    if args.reweight:
        from select_manual_sample import stratum

        population = Counter(stratum(r["text"]) for r in read_jsonl(Path("data/comments.jsonl")))
        in_test = Counter(stratum(r["text"]) for r in reference)
        weights = [population[stratum(r["text"])] / in_test[stratum(r["text"])] for r in reference]

    rng = random.Random(0)
    pairs = []
    for _ in range(args.samples):
        if weights:
            sample = rng.choices(reference, weights, k=len(reference))
        else:
            sample = [rng.choice(reference) for _ in reference]
        pairs.append((score(a, sample), score(b, sample)))
    diffs = sorted(x - y for x, y in pairs)
    low, high = diffs[int(0.025 * args.samples)], diffs[int(0.975 * args.samples) - 1]
    if weights:  # the weighted scores are estimated by the mean over the weighted samples
        score_a, score_b = mean(x for x, _ in pairs), mean(y for _, y in pairs)
    else:
        score_a, score_b = score(a, reference), score(b, reference)
    name = "test, real distribution" if weights else args.split
    print(f"{name}: A {score_a:.3f}   B {score_b:.3f}   "
          f"A - B {score_a - score_b:+.3f}, 95% interval [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
