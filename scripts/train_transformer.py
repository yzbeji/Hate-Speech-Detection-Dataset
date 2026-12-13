"""Fine-tune a pretrained transformer (Romanian BERT, XLM-R, ...) on data/splits/train.jsonl.

A tenth of train, grouped by post, is held out to choose the epoch (the same tenth for every model and seed; the score
there measures agreement with the Opus labels). The model of the best epoch writes its predictions (label and class
probabilities) for that validation tenth, dev, test, audit and the robustness sets to --out, each row marked with its
split. Robustness sets: test without diacritics (ids end in _nodiacritics) and data/robustness/traps.jsonl.

--target-weight adds a second task: predicting who the comment targets (the `target` field, grouped); --lora trains
LoRA adapters on a 4-bit model (QLoRA) instead of all the weights, for decoder LLMs such as Qwen3.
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
from sklearn.feature_extraction.text import strip_accents_unicode
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from evaluate_llm_labels import LABELS, macro_f1, read_jsonl

TARGETS = ["none", "person", "political", "lgbt", "ethnic_national_religious", "other_group"]
ETHNIC_NATIONAL_RELIGIOUS = {"roma", "rrom", "ethnic-other", "jews", "hungarians", "ukrainians", "romanians", "russians",
                             "moldovans", "americans", "israelis", "palestinians", "migrants", "afghans", "muslims",
                             "religious", "national"}


def target_group(target: str | None) -> str | None:
    """The `target` field (free text, e.g. "group:roma") as one of TARGETS; None when it is missing."""
    if not target or target == "unknown":
        return None
    if target in ("none", "person"):
        return target
    group = target.removeprefix("group:")
    if group == "political":
        return "political"
    if group in ("LGBT", "transgender"):
        return "lgbt"
    return "ethnic_national_religious" if group in ETHNIC_NATIONAL_RELIGIOUS else "other_group"


def robustness_sets(test: list[dict]) -> dict[str, list[dict]]:
    sets = {"test_nodiacritics": [r | {"id": f"{r['id']}_nodiacritics", "text": strip_accents_unicode(r["text"])}
                                  for r in test]}
    traps = Path("data/robustness/traps.jsonl")
    if traps.exists():
        sets["traps"] = read_jsonl(traps)
    return sets


def clean(text: str) -> str:
    # Romanian BERT was trained on comma-below ș ț; the cedilla forms ş ţ are still common in typed text
    return text.translate(str.maketrans("şţŞŢ", "șțȘȚ"))


def encode(tokenizer, rows: list[dict], max_length: int, context: bool = False) -> dict:
    texts = [clean(r["text"]) for r in rows]
    if context:  # two segments: parent comment (empty if there is none), then the comment to label
        parents = [clean(r.get("parent_text") or "") for r in rows]
        # longest_first: only_first fails when the comment alone is longer than max_length
        return tokenizer(parents, texts, padding=True, truncation="longest_first", max_length=max_length,
                         return_tensors="pt").to("cuda")
    return tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to("cuda")


def predict(model, tokenizer, rows: list[dict], batch_size: int, max_length: int,
            context: bool = False) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(rows), batch_size):
            logits = model(**encode(tokenizer, rows[i:i + batch_size], max_length, context)).logits[:, :len(LABELS)]
            probs.append(logits.float().softmax(-1).cpu())
    return torch.cat(probs).numpy()


def split_train(train: list[dict]) -> tuple[list[dict], list[dict]]:
    """The part of train the models learn from and the validation tenth, grouped by post; fixed for every model."""
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=0)
    fit_idx, val_idx = next(folds.split(train, [r["label"] for r in train], [r["post_hash"] for r in train]))
    return [train[i] for i in fit_idx], [train[i] for i in val_idx]


def score(rows: list[dict], probs: np.ndarray) -> float:
    return macro_f1([r["label"] for r in rows], [LABELS[i] for i in probs.argmax(1)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="dumitrescustefan/bert-base-romanian-cased-v1")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none",
                        help="balanced: errors on rarer classes count more in the loss")
    parser.add_argument("--only-sure", action="store_true",
                        help="train only on the labels Opus marked sure; the validation tenth does not change")
    parser.add_argument("--exclude", type=Path,
                        help="leave the comments of this file (scripts/find_label_issues.py) out of the training part; "
                             "the validation tenth does not change")
    parser.add_argument("--context", action="store_true",
                        help="also give the model the parent comment, as a first segment before the comment")
    parser.add_argument("--augment", nargs="+", type=Path, default=[],
                        help="augmented comments (scripts/augment.py); only copies of training comments are used")
    parser.add_argument("--target-weight", type=float, default=0.0,
                        help="weight of the second task, predicting the target group (0: single task)")
    parser.add_argument("--lora", type=int, default=0, help="LoRA rank; 0 trains all the weights")
    parser.add_argument("--save", type=Path, help="directory to save the model of the best epoch")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--splits", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, help="default: results/predictions/<model>_s<seed>.jsonl")
    args = parser.parse_args()
    out = args.out or Path(f"results/predictions/{args.model.split('/')[-1]}_s{args.seed}.jsonl")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train, dev, test, audit = (read_jsonl(args.splits / f"{name}.jsonl") for name in ("train", "dev", "test", "audit"))
    fit, val = split_train(train)
    if args.only_sure:
        fit = [r for r in fit if r["confidence"] == "sure"]
    if args.exclude:
        excluded = {r["id"] for r in read_jsonl(args.exclude)}
        fit = [r for r in fit if r["id"] not in excluded]
    fit_ids = {r["id"] for r in fit}
    extra = [r for path in args.augment for r in read_jsonl(path) if r["source_id"] in fit_ids]
    fit += extra
    print(f"training on {len(fit)} ({len(extra)} augmented), choosing the epoch on {len(val)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    num_labels = len(LABELS) + (len(TARGETS) if args.target_weight else 0)  # one output layer, split in two tasks
    if args.lora:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                          bnb_4bit_compute_dtype=torch.bfloat16)
        # use_kernels=False: no optimized layers fetched from the Hub at load time (they fail offline)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=num_labels,
                                                                   quantization_config=quantization, device_map={"": 0},
                                                                   use_kernels=False)
        model.config.pad_token_id = tokenizer.pad_token_id  # decoders classify from the last token that is not padding
        model = prepare_model_for_kbit_training(model)  # gradient checkpointing; norms and the new head in float32
        model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=args.lora, lora_alpha=2 * args.lora,
                                                 lora_dropout=0.05, target_modules="all-linear"))
    else:
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=num_labels).to("cuda")
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{sum(p.numel() for p in trainable) / 1e6:.1f}M trainable parameters")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(fit) / args.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    label_id = {label: i for i, label in enumerate(LABELS)}
    target_id = {target: i for i, target in enumerate(TARGETS)}
    weight = None
    if args.class_weight == "balanced":
        counts = Counter(r["label"] for r in fit)
        weight = torch.tensor([len(fit) / (len(LABELS) * counts[label]) for label in LABELS], device="cuda")

    best_score, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = random.sample(fit, len(fit))
        for i in range(0, len(order), args.batch_size):
            rows = order[i:i + args.batch_size]
            labels = torch.tensor([label_id[r["label"]] for r in rows], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**encode(tokenizer, rows, args.max_length, args.context)).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :len(LABELS)].float(), labels, weight=weight)
            if args.target_weight:
                targets = torch.tensor([target_id.get(target_group(r.get("target")), -100) for r in rows], device="cuda")
                if (targets != -100).any():  # augmented copies have no target
                    loss = loss + args.target_weight * torch.nn.functional.cross_entropy(
                        logits[:, len(LABELS):].float(), targets, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        val_score = score(val, predict(model, tokenizer, val, args.batch_size, args.max_length, args.context))
        print(f"epoch {epoch}: validation macro-F1 {val_score:.3f}")
        if val_score > best_score:
            # only the trained weights: with LoRA the frozen 4-bit model stays as it is
            best_score, best_state = val_score, {k: v.detach().cpu().clone() for k, v in model.named_parameters()
                                                 if v.requires_grad}

    model.load_state_dict(best_state, strict=False)
    if args.save:
        model.save_pretrained(args.save)
        tokenizer.save_pretrained(args.save)
    splits = {"validation": val, "dev": dev, "test": test, "audit": audit, **robustness_sets(test)}
    probs = {name: predict(model, tokenizer, rows, 64, args.max_length, args.context) for name, rows in splits.items()}
    print(f"best validation macro-F1 {best_score:.3f}   dev {score(dev, probs['dev']):.3f}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for name, rows in splits.items():
            for r, p in zip(rows, probs[name]):
                f.write(json.dumps({"id": r["id"], "split": name, "label": LABELS[p.argmax()],
                                    "probs": {label: round(float(x), 4) for label, x in zip(LABELS, p)}}) + "\n")
    print(f"{sum(map(len, splits.values()))} predictions -> {out}")


if __name__ == "__main__":
    main()
