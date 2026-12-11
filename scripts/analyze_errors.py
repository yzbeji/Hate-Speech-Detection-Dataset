"""Where a model goes wrong on the test set, compared with Opus, and how good it is on the comments it is sure about.

  python scripts/analyze_errors.py results/predictions/bert-base-romanian-cased-v1_ensemble.jsonl

1. Errors: how many test comments the model and Opus get wrong, and how many of the model's errors Opus also makes.
2. The offensive / hate_speech border: how often each confuses the two classes.
3. Selective prediction: the model keeps the comments where its top probability is highest and leaves the rest to a
   human; macro-F1 on the kept comments, for several shares kept (coverage).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from evaluate_llm_labels import macro_f1, read_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", type=Path, help="a prediction file with probabilities")
    parser.add_argument("--opus", type=Path, default=Path("data/annotation/llm/test_opus.jsonl"))
    args = parser.parse_args()

    test = read_jsonl(Path("data/splits/test.jsonl"))
    model = {r["id"]: r for r in read_jsonl(args.predictions)}
    opus = {r["id"]: r["label"] for r in read_jsonl(args.opus)}
    gold = {r["id"]: r["label"] for r in test}

    wrong_model = {i for i in gold if model[i]["label"] != gold[i]}
    wrong_opus = {i for i in gold if opus[i] != gold[i]}
    both = wrong_model & wrong_opus
    same = sum(model[i]["label"] == opus[i] for i in both)
    print(f"errors on {len(gold)} test comments: model {len(wrong_model)}, Opus {len(wrong_opus)}, both {len(both)} "
          f"({len(both) / len(wrong_model):.0%} of the model's errors; same wrong label in {same})")
    print(f"model agrees with Opus on {sum(model[i]['label'] == opus[i] for i in gold) / len(gold):.0%} of test, "
          f"with the human on {1 - len(wrong_model) / len(gold):.0%}")

    for name, pred in (("model", {i: r["label"] for i, r in model.items()}), ("Opus", opus)):
        swaps = Counter((gold[i], pred[i]) for i in gold if {gold[i], pred[i]} == {"offensive", "hate_speech"})
        print(f"{name}: offensive -> hate_speech {swaps['offensive', 'hate_speech']}, "
              f"hate_speech -> offensive {swaps['hate_speech', 'offensive']}, "
              f"hate_speech -> neutral {sum(gold[i] == 'hate_speech' and pred[i] == 'neutral' for i in gold)}")

    ranked = sorted(gold, key=lambda i: max(model[i]["probs"].values()), reverse=True)
    print("\nthe model keeps its most confident comments, the rest go to a human; Opus scored on the same comments")
    print("coverage  macro-F1  Opus")
    for coverage in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        kept = ranked[:round(coverage * len(ranked))]
        print(f"{coverage:8.0%}  {macro_f1([gold[i] for i in kept], [model[i]['label'] for i in kept]):8.3f}"
              f"  {macro_f1([gold[i] for i in kept], [opus[i] for i in kept]):.3f}")


if __name__ == "__main__":
    main()
