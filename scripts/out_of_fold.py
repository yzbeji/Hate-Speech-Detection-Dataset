"""Out-of-fold predictions for data/splits/train.jsonl, the first step of finding wrong labels (experiment 3.3).

The training comments are split in 5 folds, grouped by post. Each round trains a model on 4 folds and predicts the fold
left out, so every comment gets class probabilities from a model that never saw it. A model that had seen the comment
could repeat its label from memory, right or wrong. Comments where these probabilities contradict the Opus label are
the suspicious ones (cleanlab, the next step).

The epochs are fixed: choosing the best epoch on the fold left out would let the model see its labels.
Writes one row per comment to --out: id, the given (Opus) label, the predicted label and the probabilities.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer

from evaluate_llm_labels import LABELS, macro_f1, read_jsonl
from human_vs_opus import train_model
from train_transformer import predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="dumitrescustefan/bert-base-romanian-cased-v1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--train", type=Path, default=Path("data/splits/train.jsonl"))
    parser.add_argument("--out", type=Path, help="default: results/out_of_fold/bert_s<seed>.jsonl")
    args = parser.parse_args()
    out = args.out or Path(f"results/out_of_fold/bert_s{args.seed}.jsonl")

    rows = read_jsonl(args.train)
    given = {r["id"]: r["label"] for r in rows}
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    probs = np.zeros((len(rows), len(LABELS)))
    splits = GroupKFold(n_splits=args.folds).split(rows, groups=[r["post_hash"] for r in rows])
    for fold, (fit_idx, held_idx) in enumerate(splits, 1):
        fit, held = [rows[i] for i in fit_idx], [rows[i] for i in held_idx]
        print(f"fold {fold}: training on {len(fit)}, predicting {len(held)} {dict(Counter(r['label'] for r in held))}",
              flush=True)
        model = train_model(fit, given, tokenizer, 100 * args.seed + fold, args)
        probs[held_idx] = predict(model, tokenizer, held, 64, args.max_length)
        del model
        torch.cuda.empty_cache()

    predicted = [LABELS[i] for i in probs.argmax(1)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r, label, row in zip(rows, predicted, probs):
            f.write(json.dumps({"id": r["id"], "given": r["label"], "label": label,
                                "probs": {name: round(float(x), 4) for name, x in zip(LABELS, row)}}) + "\n")
    differ = sum(r["label"] != label for r, label in zip(rows, predicted))
    print(f"macro-F1 against the Opus labels {macro_f1([r['label'] for r in rows], predicted):.3f}, "
          f"{differ} comments with another label")
    print(f"{len(rows)} predictions -> {out}")


if __name__ == "__main__":
    main()
