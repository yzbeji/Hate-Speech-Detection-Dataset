"""Find the training labels that are probably wrong, from out-of-fold predictions (experiment 3.3).

Confident learning, the idea behind the cleanlab library (its filter_by="confident_learning" rule), written out here:
1. average the probabilities of the files given (the seeds of scripts/out_of_fold.py);
2. the threshold of a class is the mean probability the model gives it on the comments that carry that label;
3. a comment is suspicious if the model is confident (above the threshold) in another class than the given label. If it
   is above the threshold for several classes, the most probable one counts.
The thresholds per class matter: the model is less sure about hate_speech than about neutral in general, so the same
probability can be high for one and ordinary for the other.

Writes the suspicious comments to --out, the most suspicious first. Suspicious does not mean wrong, the model makes
mistakes too, so --review shows a random sample of them without the two labels, asks for yours, and reports whom you
agree with. The answers are saved after each comment; run the command again to continue.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from evaluate_llm_labels import LABELS, read_jsonl

KEYS = {"n": "neutral", "o": "offensive", "h": "hate_speech"}


def find_issues(rows: list[dict]) -> tuple[dict[str, float], list[dict]]:
    """rows: id, given, probs. Returns the threshold of each class and the suspicious rows, with a suggested label."""
    thresholds = {label: mean(r["probs"][label] for r in rows if r["given"] == label) for label in LABELS}
    issues = []
    for r in rows:
        confident = [label for label in LABELS if r["probs"][label] >= thresholds[label]]
        if not confident:
            continue
        suggested = max(confident, key=lambda label: r["probs"][label])
        if suggested != r["given"]:
            issues.append(r | {"suggested": suggested})
    return thresholds, sorted(issues, key=lambda r: r["probs"][r["given"]])


def review(issues: list[dict], comments: dict[str, dict], path: Path, size: int) -> None:
    answers = {r["id"]: r["label"] for r in read_jsonl(path)} if path.exists() else {}
    # sampled from all the issues, not only the most suspicious, so the result describes the whole list
    sample = random.Random(0).sample(sorted(issues, key=lambda r: r["id"]), min(size, len(issues)))
    for i, r in enumerate(sample, 1):
        if r["id"] in answers:
            continue
        print(f"\n--- {i}/{len(sample)} ---")
        if comments[r["id"]].get("parent_text"):
            print(f"PARENT:  {comments[r['id']]['parent_text']}")
        print(f"COMMENT: {comments[r['id']]['text']}")
        key = ""
        while key not in (*KEYS, "q"):
            key = input("n = neutral, o = offensive, h = hate_speech, q = stop: ").strip().lower()
        if key == "q":
            print("stopped; run the same command to continue")
            return
        answers[r["id"]] = KEYS[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], "label": KEYS[key]}) + "\n")

    verdicts = Counter("Opus" if answers[r["id"]] == r["given"] else
                       "BERT" if answers[r["id"]] == r["suggested"] else "neither" for r in sample)
    print(f"\nyou reviewed {len(sample)} suspicious comments and agree with:")
    print(f"  Opus, the label was right:       {verdicts['Opus']}")
    print(f"  BERT, the label was wrong:       {verdicts['BERT']}")
    print(f"  neither, wrong in another way:   {verdicts['neither']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="+", type=Path, help="files of scripts/out_of_fold.py, one per seed")
    parser.add_argument("--train", type=Path, default=Path("data/splits/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/out_of_fold/label_issues.jsonl"))
    parser.add_argument("--review", type=int, metavar="N", help="label N random suspicious comments yourself")
    parser.add_argument("--answers", type=Path, default=Path("results/out_of_fold/review.jsonl"))
    args = parser.parse_args()

    comments = {r["id"]: r for r in read_jsonl(args.train)}
    runs = [{r["id"]: r["probs"] for r in read_jsonl(path)} for path in args.predictions]
    if any(run.keys() != comments.keys() for run in runs):
        parser.error("a predictions file does not cover exactly the comments of --train")
    rows = [{"id": i, "given": r["label"], "probs": {label: mean(run[i][label] for run in runs) for label in LABELS}}
            for i, r in comments.items()]
    thresholds, issues = find_issues(rows)
    if args.review:
        review(issues, comments, args.answers, args.review)
        return

    total = Counter(r["given"] for r in rows)
    found = Counter((r["given"], r["suggested"]) for r in issues)
    print(f"{len(issues)} suspicious labels of {len(rows)} ({len(issues) / len(rows):.1%})")
    for given in LABELS:
        n = sum(count for (g, _), count in found.items() if g == given)
        to = ", ".join(f"{found[given, s]} -> {s}" for s in LABELS if s != given)
        print(f"  {given:<12} threshold {thresholds[given]:.2f}   {n} of {total[given]} ({n / total[given]:.0%}): {to}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in issues:
            f.write(json.dumps({"id": r["id"], "given": r["given"], "suggested": r["suggested"],
                                "probs": {label: round(p, 4) for label, p in r["probs"].items()}}) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
