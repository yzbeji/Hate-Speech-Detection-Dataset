"""Augment the offensive and hate_speech comments of train and write one copy per comment to data/augmentation/.

Only comments the models train on are augmented, never the validation tenth (train_transformer.split_train).

  noise           no diacritics plus one or two typos (two letters swapped, or one dropped) -> noise.jsonl
  backtranslation Romanian -> English -> Romanian with MarianMT models                          -> backtranslation.jsonl
  llm-batches     the comments in batches of 150, for paraphrasing by Claude                     -> llm_batches/
  llm-collect     gathers the paraphrases written to llm_out/ and counts the refusals             -> llm.jsonl

Every output row: id, source_id (the original comment), method, text, label (the original's), post_hash.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from sklearn.feature_extraction.text import strip_accents_unicode

from evaluate_llm_labels import read_jsonl
from train_transformer import split_train

OUT = Path("data/augmentation")


def typos(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    candidates = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
    for i in rng.sample(candidates, min(len(candidates), rng.choice((1, 2)))):
        w, j = words[i], rng.randrange(1, len(words[i]) - 1)
        words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < 0.5 else w[:j] + w[j + 1:]
    return " ".join(words)


def translate(texts: list[str], model_name: str, batch_size: int = 32) -> list[str]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to("cuda").eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                          max_length=256).to("cuda")
        with torch.no_grad():
            generated = model.generate(**batch, num_beams=4, max_new_tokens=256)
        out += tokenizer.batch_decode(generated, skip_special_tokens=True)
    return out


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} rows -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["noise", "backtranslation", "llm-batches", "llm-collect"])
    args = parser.parse_args()

    fit, _ = split_train(read_jsonl(Path("data/splits/train.jsonl")))
    sources = [r for r in fit if r["label"] in {"offensive", "hate_speech"}]
    by_id = {r["id"]: r for r in sources}

    def row(source: dict, method: str, text: str) -> dict:
        return {"id": f"{source['id']}_{method}", "source_id": source["id"], "method": method, "text": text,
                "label": source["label"], "post_hash": source["post_hash"]}

    if args.step == "noise":
        rng = random.Random(0)
        rows = [row(r, "noise", typos(strip_accents_unicode(r["text"]), rng)) for r in sources]
        write(OUT / "noise.jsonl", [r for r in rows if r["text"] != by_id[r["source_id"]]["text"]])
    elif args.step == "backtranslation":
        english = translate([r["text"] for r in sources], "Helsinki-NLP/opus-mt-roa-en")
        romanian = translate(english, "Helsinki-NLP/opus-mt-tc-big-en-ro")
        write(OUT / "backtranslation.jsonl", [row(r, "backtranslation", t) for r, t in zip(sources, romanian)])
    elif args.step == "llm-batches":
        for k in range(0, len(sources), 150):
            write(OUT / "llm_batches" / f"batch_{k // 150:02d}.jsonl",
                  [{"id": r["id"], "label": r["label"], "text": r["text"]} for r in sources[k:k + 150]])
    else:
        answers = {r["id"]: r.get("paraphrase") for path in sorted((OUT / "llm_out").glob("*.jsonl"))
                   for r in read_jsonl(path)}
        refused = sum(answers.get(i) is None and i in answers for i in by_id)
        missing = sum(i not in answers for i in by_id)
        print(f"{len(by_id)} comments: {refused} refused, {missing} missing")
        write(OUT / "llm.jsonl", [row(r, "llm", answers[r["id"]]) for r in sources if answers.get(r["id"])])


if __name__ == "__main__":
    main()
