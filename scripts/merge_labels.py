"""Merge manual and model labels into the labeled dataset.

Every comment of data/comments.jsonl gets a label: the manual (adjudicated) label when one exists,
otherwise the Opus label. `label_source` records where each label came from.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

LABELS = {"neutral", "offensive", "hate_speech"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/comments.jsonl"))
    parser.add_argument("--manual", type=Path, default=Path("data/annotation/manual_labels.jsonl"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/annotation/llm/rest"))
    parser.add_argument("--model-name", default="opus-5.5")
    parser.add_argument("--out", type=Path, default=Path("data/comments_labeled.jsonl"))
    args = parser.parse_args()

    labels: dict[str, dict] = {}
    for r in read_jsonl(args.manual):
        labels[r["id"]] = {"label": r["label"], "target": r.get("target") or None,
                           "label_source": "manual", "label_confidence": None}
    for path in sorted(args.model_dir.glob("opus_*.jsonl")):
        for r in read_jsonl(path):
            if r["id"] in labels:
                raise SystemExit(f"{r['id']} is labeled twice")
            labels[r["id"]] = {"label": r["label"], "target": r.get("target") or None,
                               "label_source": args.model_name, "label_confidence": r["confidence"]}

    records = read_jsonl(args.input)
    missing = [r["id"] for r in records if r["id"] not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} comments have no label, e.g. {missing[:3]}")
    bad = [i for i, v in labels.items() if v["label"] not in LABELS]
    if bad:
        raise SystemExit(f"invalid labels for {bad[:3]}")

    with args.out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({**r, **labels[r["id"]]}, ensure_ascii=False) + "\n")

    print(f"{len(records)} comments -> {args.out}")
    print("labels:", dict(Counter(labels[r["id"]]["label"] for r in records)))
    print("sources:", dict(Counter(labels[r["id"]]["label_source"] for r in records)))


if __name__ == "__main__":
    main()
