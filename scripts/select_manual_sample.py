"""Select the comments to be labeled manually and write them to an Excel sheet.

Hate speech is rare, so a plain random sample would hold few examples of it. Comments are first split
into strata by keywords (mentions of a targeted group / insults and vulgarities / other), and each stratum
gets a fixed share of the sample. The strata are only a selection aid: they are not labels, and the
annotator does not see them while labeling (they are written to a separate file).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

LABELS = ("neutral", "offensive", "hate_speech")

GROUP_RE = re.compile(
    r"țig|tig[ae]n|rrom|\brom[ia]\b|cioar|cioroi|negr|evrei|jidan|unguri|bozgor|musulm|arab|imigr|lgb|homo|gay"
    r"|poponar|bulangi|travest|trans\b|transgen|lesbi|femeil|muieri|curv|ortodox|pocăi|pocai|asiat|chinez"
    r"|ucrain|rus[ie]|nepal|indien|pakist",
    re.I,
)
INSULT_RE = re.compile(
    r"pul[aăiau]|\bpzd|pizd|muie|futu|fut |dracu|prost|idiot|cretin|imbecil|bou\b|boule|vac[aă]\b|retard"
    r"|handicap|nesimț|nesimt|jeg|gunoi|ratat|tâmpit|tampit|căcat|cacat|labagi|sugi|dobitoc|animal|porc|mizer"
    r"|scârb|scarb|nenorocit|sclav|slug|tont|fraier|penibil|ciumă|ciuma",
    re.I,
)
SHARES = {"group_terms": 0.345, "insult_vulgar": 0.345, "other": 0.31}


def stratum(text: str) -> str:
    if GROUP_RE.search(text):
        return "group_terms"
    if INSULT_RE.search(text):
        return "insult_vulgar"
    return "other"


def select(records: list[dict], size: int, forced: list[str], seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_id = {r["id"]: r for r in records}
    chosen = [by_id[i] for i in forced if i in by_id]
    taken = {r["id"] for r in chosen}
    for name, share in SHARES.items():
        quota = round(size * share) - sum(stratum(r["text"]) == name for r in chosen)
        pool = [r for r in records if r["id"] not in taken and stratum(r["text"]) == name]
        chosen += rng.sample(pool, min(max(quota, 0), len(pool)))
    rng.shuffle(chosen)
    return chosen[:size]


def write_sheet(chosen: list[dict], by_id: dict[str, dict], path: Path) -> None:
    # imported here so that stratum() can be used without openpyxl
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "etichetare"
    ws.append(["nr", "id", "post_hash", "is_reply", "parent_text", "text", "label", "target", "notes"])
    for n, r in enumerate(chosen, 1):
        parent = by_id.get(r.get("parent_id") or "", {}).get("text", "")
        ws.append([n, r["id"], r["post_hash"], r["is_reply"], parent, r["text"], "", "", ""])
    last = len(chosen) + 1
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"G2:G{last}")
    for col, width in zip("ABCDEFGHI", [6, 16, 14, 8, 45, 70, 14, 16, 35]):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    fill = PatternFill("solid", fgColor="FFF2CC")
    for col in "GHI":
        for k in range(1, last + 1):
            ws[f"{col}{k}"].fill = fill
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:I{last}"
    wb.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/comments.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/annotation"))
    parser.add_argument("--fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-ids", type=Path, help="CSV with an 'id' column: comments that must be included")
    args = parser.parse_args()

    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {r["id"]: r for r in records}
    forced = []
    if args.force_ids:
        with args.force_ids.open(encoding="utf-8") as f:
            forced = [row["id"] for row in csv.DictReader(f)]
    size = round(len(records) * args.fraction)
    chosen = select(records, size, forced, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"manual_{round(args.fraction * 100)}pct"
    write_sheet(chosen, by_id, args.out_dir / f"{name}.xlsx")
    with (args.out_dir / f"{name}_selection.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "stratum", "forced"])
        for r in chosen:
            writer.writerow([r["id"], stratum(r["text"]), r["id"] in forced])
    counts = {s: sum(stratum(r["text"]) == s for r in chosen) for s in SHARES}
    print(f"{len(chosen)} of {len(records)} comments selected: {counts}")


if __name__ == "__main__":
    main()
