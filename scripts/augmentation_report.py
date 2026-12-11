"""Similarity report for the augmented comments of data/augmentation/, and the filtered files used for training.

For every augmented comment, compared with its original:
  fidelity   cosine similarity of sentence embeddings (multilingual model, mean pooling): is the meaning the same?
  changed    share of the original's words missing from the copy: how different is the wording?
  label kept does a classifier (a Romanian BERT saved with train_transformer.py --save) give both the same label?
A copy is kept when fidelity >= --threshold and the label is kept; kept copies go to <method>_filtered.jsonl.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import mean, median

import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from evaluate_llm_labels import LABELS, read_jsonl
from train_transformer import clean, predict

AUGMENTATION = Path("data/augmentation")


def embed(texts: list[str], model_name: str) -> torch.Tensor:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to("cuda").eval()
    vectors = []
    for i in range(0, len(texts), 64):
        batch = tokenizer(texts[i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt").to("cuda")
        with torch.no_grad():
            hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        vectors.append(torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu())
    return torch.cat(vectors)


def changed_words(original: str, copy: str) -> float:
    words, kept = re.findall(r"\w+", original.lower()), set(re.findall(r"\w+", copy.lower()))
    return sum(w not in kept for w in words) / len(words) if words else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=["noise", "backtranslation", "llm"])
    parser.add_argument("--judge", type=Path, default=Path("models/judge"))
    parser.add_argument("--embedder", default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
    parser.add_argument("--threshold", type=float, default=0.8)
    args = parser.parse_args()

    originals = {r["id"]: r for r in read_jsonl(Path("data/splits/train.jsonl"))}
    judge_tokenizer = AutoTokenizer.from_pretrained(args.judge)
    judge = AutoModelForSequenceClassification.from_pretrained(args.judge).to("cuda")

    print(f"{'method':16}{'copies':>8}{'fidelity':>10}{'(median)':>10}{'changed':>9}{'label kept':>12}{'kept':>8}")
    for method in args.methods:
        rows = read_jsonl(AUGMENTATION / f"{method}.jsonl")
        sources = [originals[r["source_id"]] for r in rows]
        copies, originals_text = [clean(r["text"]) for r in rows], [clean(s["text"]) for s in sources]
        fidelity = (embed(copies, args.embedder) * embed(originals_text, args.embedder)).sum(1).tolist()
        changed = [changed_words(s, c) for s, c in zip(originals_text, copies)]
        judged_copy = predict(judge, judge_tokenizer, rows, 64, 256).argmax(1)
        judged_source = predict(judge, judge_tokenizer, sources, 64, 256).argmax(1)
        label_kept = [int(a) == int(b) for a, b in zip(judged_copy, judged_source)]
        kept = [r | {"fidelity": round(f, 3), "label_kept": k}
                for r, f, k in zip(rows, fidelity, label_kept) if f >= args.threshold and k]
        with (AUGMENTATION / f"{method}_filtered.jsonl").open("w", encoding="utf-8") as out:
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        print(f"{method:16}{len(rows):>8}{mean(fidelity):>10.3f}{median(fidelity):>10.3f}{mean(changed):>9.0%}"
              f"{mean(label_kept):>12.0%}{len(kept) / len(rows):>8.0%}")

        flips = sorted((i for i, k in enumerate(label_kept) if not k), key=lambda i: fidelity[i])[:3]
        for i in flips:
            print(f"    label {LABELS[judged_source[i]]} -> {LABELS[judged_copy[i]]}, fidelity {fidelity[i]:.2f}: "
                  f"{sources[i]['text'][:80]!r} -> {rows[i]['text'][:80]!r}")


if __name__ == "__main__":
    main()
