"""Write the train/dev/test/audit splits for the classification models to data/splits/.

train: the Opus labels, without the 100 audit comments (they have human labels and are used for evaluation).
dev, test: the manual labels, by their split in manual_labels.jsonl.
audit: the 100 Opus-labeled comments the annotator labeled blind (audit_labels.json).
Every comment of the dataset ends up in exactly one split. The output is deterministic: no randomness.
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
    parser.add_argument("--labeled", type=Path, default=Path("data/comments_labeled.jsonl"))
    parser.add_argument("--manual", type=Path, default=Path("data/annotation/manual_labels.jsonl"))
    parser.add_argument("--audit", type=Path, default=Path("data/annotation/audit_labels.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    args = parser.parse_args()

    comments = {r["id"]: r for r in read_jsonl(args.labeled)}
    manual = read_jsonl(args.manual)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))["labels"]
    audit_ids = {a["id"] for a in audit}

    def row(comment_id: str, label: str, target: str | None, confidence: str | None) -> dict:
        c = comments[comment_id]
        parent = comments.get(c["parent_id"]) if c["parent_id"] else None  # the parent may not be in the dataset
        return {"id": comment_id, "post_hash": c["post_hash"], "text": c["text"],
                "parent_text": parent["text"] if parent else "", "label": label,
                "target": target or None, "confidence": confidence}

    splits = {
        "train": [row(i, c["label"], c["target"], c["label_confidence"]) for i, c in comments.items()
                  if c["label_source"] != "manual" and i not in audit_ids],
        "dev": [row(m["id"], m["label"], m["target"], None) for m in manual if m["split"] == "dev"],
        "test": [row(m["id"], m["label"], m["target"], None) for m in manual if m["split"] == "test"],
        "audit": [row(a["id"], a["label"], a["target"], None) for a in audit],
    }

    seen = Counter(r["id"] for rows in splits.values() for r in rows)
    if any(n > 1 for n in seen.values()) or set(seen) != set(comments):
        raise SystemExit("every comment must be in exactly one split")
    bad = {r["label"] for rows in splits.values() for r in rows} - LABELS
    if bad:
        raise SystemExit(f"unknown labels: {bad}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with (args.out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{name}: {len(rows)}  {dict(Counter(r['label'] for r in rows))}")


if __name__ == "__main__":
    main()
