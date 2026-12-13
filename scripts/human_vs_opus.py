"""Compare two teachers on the same comments: human labels or Opus labels (experiment 3.4).

The test comments have both labels. They are split in 5 folds, grouped by post. In each round two models start from the
same pretrained weights and learn from the same 4 folds in the same order, one from the human labels and one from the
Opus labels; both predict the fold left out. After 5 rounds every comment has a prediction from models that never saw
it. These models train on test comments, so their scores must not be compared with the other models' test scores.

There is no validation part (too few comments), so the number of epochs is fixed before seeing any score.
Writes <out-dir>/human-vs-opus_{human,opus}_s<seed>.jsonl, in the format of train_transformer.py; score them against
the human labels with evaluate_llm_labels.py and compare_models.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from evaluate_llm_labels import LABELS, macro_f1, read_jsonl
from train_transformer import encode, predict


def train_model(rows: list[dict], labels: dict[str, str], tokenizer, seed: int, args: argparse.Namespace):
    """Fine-tune a new model on rows, with the label of each comment taken from labels (id -> label)."""
    # the same seed for both teachers: same new output layer, same order of the comments, only the labels differ
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(LABELS)).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(rows) / args.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    model.train()
    for _ in range(args.epochs):
        order = rng.sample(rows, len(rows))
        for i in range(0, len(order), args.batch_size):
            batch = order[i:i + args.batch_size]
            target = torch.tensor([LABELS.index(labels[r["id"]]) for r in batch], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**encode(tokenizer, batch, args.max_length)).logits
            torch.nn.functional.cross_entropy(logits.float(), target).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="dumitrescustefan/bert-base-romanian-cased-v1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--test", type=Path, default=Path("data/splits/test.jsonl"), help="comments and human labels")
    parser.add_argument("--opus", type=Path, default=Path("data/annotation/llm/test_opus.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/predictions"))
    args = parser.parse_args()

    rows = read_jsonl(args.test)
    human = {r["id"]: r["label"] for r in rows}
    opus = {r["id"]: r["label"] for r in read_jsonl(args.opus)}
    teachers = {"human": human, "opus": {r["id"]: opus[r["id"]] for r in rows}}
    differ = sum(human[i] != teachers["opus"][i] for i in human)
    print(f"{len(rows)} comments, the two teachers disagree on {differ}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    probs = {teacher: np.zeros((len(rows), len(LABELS))) for teacher in teachers}
    # the folds are fixed, like the validation tenth of train_transformer.py; only the training changes with the seed
    # GroupKFold balances the fold sizes; a stratified split gave folds of 40 to 187 comments, as posts are uneven
    splits = GroupKFold(n_splits=args.folds).split(rows, groups=[r["post_hash"] for r in rows])
    for fold, (fit_idx, held_idx) in enumerate(splits, 1):
        fit, held = [rows[i] for i in fit_idx], [rows[i] for i in held_idx]
        print(f"fold {fold}: training on {len(fit)}, predicting {len(held)} {dict(Counter(r['label'] for r in held))}",
              flush=True)
        for teacher, labels in teachers.items():
            model = train_model(fit, labels, tokenizer, 100 * args.seed + fold, args)
            probs[teacher][held_idx] = predict(model, tokenizer, held, 64, args.max_length)
            del model
            torch.cuda.empty_cache()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for teacher, p in probs.items():
        predicted = [LABELS[i] for i in p.argmax(1)]
        out = args.out_dir / f"human-vs-opus_{teacher}_s{args.seed}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for r, label, row in zip(rows, predicted, p):
                f.write(json.dumps({"id": r["id"], "split": "test", "label": label,
                                    "probs": {name: round(float(x), 4) for name, x in zip(LABELS, row)}}) + "\n")
        score = macro_f1([r["label"] for r in rows], predicted)
        print(f"taught by {teacher}: macro-F1 against the human labels {score:.3f}   {len(rows)} predictions -> {out}")


if __name__ == "__main__":
    main()
