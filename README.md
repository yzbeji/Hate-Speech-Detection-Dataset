# Hate Speech Detection Dataset

Comentarii în limba română de pe Instagram, pentru detecția discursului instigator la ură.
Propunerea setului: [docs/data-proposal.md](docs/data-proposal.md).
Cum a fost etichetat: [docs/labeling-report.md](docs/labeling-report.md) (ghid: [docs/annotation-guidelines.md](docs/annotation-guidelines.md)).
Modelele de clasificare: [docs/modeling-report.md](docs/modeling-report.md). Experimentele pe date: [docs/data-experiments-report.md](docs/data-experiments-report.md).

## Structură

| Cale | Ce conține |
|---|---|
| `data/comments.jsonl` | setul anonimizat, un comentariu pe rând |
| `data/comments_labeled.jsonl` | setul complet etichetat (neutral / offensive / hate_speech) |
| `data/annotation/` | etichetele manuale, ieșirile modelelor și verificările |
| `data/sample/sample.jsonl` | eșantion etichetat |
| `data/splits/` | împărțirea pentru modelele de clasificare; se generează, nu e în git |
| `results/` | rezultatele și predicțiile modelelor de clasificare |
| `data/raw/` | date brute de la scraper; conțin date personale, **nu se urcă pe GitHub** |
| `src/comment_extractor/` | scraper Instagram și TikTok (Playwright) |
| `scripts/build_dataset.py` | transformă datele brute în setul anonimizat |

## Instalare

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
playwright install chromium
```

## 1. Colectare

```bash
comment-extractor --url "https://www.instagram.com/p/<cod>/" --headed --manual-wait-seconds 60
comment-extractor --url "https://www.tiktok.com/@user/video/123" --headed --manual-wait-seconds 20
```

Platforma se alege după link. Rezultatul ajunge în `data/raw/instagram_comments.jsonl`, respectiv
`data/raw/tiktok_comments.jsonl`. Rulările pe mai multe postări se adaugă în același fișier, fără duplicate.

Cu `--headed` browserul e vizibil, ca să puteți face login sau rezolva un captcha în timpul `--manual-wait-seconds`.
Login-ul se păstrează în `.browser-profile/` (ignorat de git), deci e nevoie de el o singură dată.
Fără login, sau fără `--headed`, Instagram arată doar primele ~10–15 comentarii ale unei postări.
Toate opțiunile: `comment-extractor --help`.

## 2. Construirea setului anonimizat

```bash
$env:DATASET_SALT = "<un-secret-al-echipei>"   # cmd: set DATASET_SALT=...  Linux/macOS: export DATASET_SALT=...
python scripts/build_dataset.py
```

Citește toate fișierele `data/raw/*.jsonl` și scrie `data/comments.jsonl`:
- utilizatorul, postarea și id-urile comentariilor devin hash-uri SHA-256 cu sare;
- în text, @mențiunile devin `@USER`, iar linkurile devin `URL`;
- numele afișat al autorului se elimină.

Cu aceeași `DATASET_SALT`, id-urile rămân la fel între rulări. Fără ea, se folosește o sare aleatoare.
Sarea nu se pune în repo.

## 3. Modele de clasificare

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130   # PyTorch cu CUDA; pe Colab e deja instalat
pip install -e ".[models]"
python scripts/make_splits.py
```

`make_splits.py` scrie `data/splits/`. Nu folosește nimic aleatoriu, deci dă aceleași fișiere la fiecare rulare:

| Fișier | Comentarii | Etichetă | Folosire |
|---|---|---|---|
| `train.jsonl` | 8.058 | Opus | antrenare |
| `dev.jsonl` | 100 | umană | alegerea setărilor |
| `test.jsonl` | 450 | umană | evaluare finală; eșantion stratificat, cu mai multe comentarii jignitoare |
| `audit.jsonl` | 100 | umană | evaluare finală; eșantion aleatoriu, distribuția reală |

Fiecare rând are `id`, `post_hash`, `text`, `parent_text`, `label`, `target` și `confidence`.
- `parent_text` e textul comentariului la care răspunde; e gol dacă nu e un răspuns sau dacă părintele nu e în set.
- `confidence` (`sure` / `unsure`) există doar în `train`.
- `target` are în `train` forma dată de Opus (`none`, `person`, `group:...`), iar în `dev` și `test` e textul liber
  scris de adnotator.

**Modele.**

```bash
python scripts/train_tfidf.py                  # TF-IDF + regresie logistică; compară și variantele de prelucrare
python scripts/train_transformer.py --model dumitrescustefan/bert-base-romanian-cased-v1 --seed 1
python scripts/train_transformer.py --model FacebookAI/xlm-roberta-base --seed 1
python scripts/train_transformer.py --target-weight 0.5 --seed 1     # învață și ținta comentariului (multi-task)
python scripts/train_transformer.py --model Qwen/Qwen3-8B-Base --lora 16 --lr 1e-4 --batch-size 16 --epochs 2 --seed 1
```

**Augmentare** (copii ale comentariilor `offensive` și `hate_speech` din `train`, în `data/augmentation/`):

```bash
python scripts/augment.py noise                 # fără diacritice + greșeli de tastare
python scripts/augment.py backtranslation       # română -> engleză -> română
python scripts/augment.py llm-batches           # loturi pentru parafrazarea cu Claude (sub-agenți Claude Code)
python scripts/augment.py llm-collect           # adună parafrazele din llm_out/ și numără refuzurile
python scripts/augmentation_report.py           # fidelitate, diversitate, eticheta păstrată; scrie <metodă>_filtered.jsonl
python scripts/train_transformer.py --augment data/augmentation/llm_filtered.jsonl --seed 1 --out <fișier>
```

`augmentation_report.py` are nevoie de un BERT salvat ca „judecător”:
`python scripts/train_transformer.py --save models/judge --out <fișier>`.

După ce un model a fost descărcat o dată, rulați cu `HF_HUB_OFFLINE=1` (PowerShell: `$env:HF_HUB_OFFLINE = "1"`).
Altfel, biblioteca întreabă Hugging Face și în timpul antrenării, iar la rulări repetate serverul răspunde
`429 Too Many Requests`, iar rularea se oprește.

**Evaluare.** Modelul scrie predicțiile în `results/predictions/<experiment>.jsonl`, câte un rând
`{"id": ..., "split": ..., "label": ..., "probs": {...}}` pentru fiecare comentariu din zecimea de validare, `dev`,
`test`, `audit` și din cele două seturi de robustețe: testul fără diacritice (id-uri cu sufixul `_nodiacritics`) și
propozițiile-capcană din `data/robustness/traps.jsonl` (id-uri `trap_XX`). Apoi:

```bash
python scripts/evaluate_llm_labels.py --manual data/splits/test.jsonl --model bert results/predictions/bert.jsonl --model opus-5.5 data/annotation/llm/test_opus.jsonl --disagreements data/splits/disagreements.jsonl
python scripts/evaluate_llm_labels.py --manual data/splits/audit.jsonl --model bert results/predictions/bert.jsonl --model opus-5.5 data/comments_labeled.jsonl --disagreements data/splits/disagreements.jsonl
```

```bash
python scripts/compare_models.py --a <predicții A...> --b <predicții B...> --split test   # interval de încredere
python scripts/robustness.py bert=<predicții,...> tfidf=results/predictions/tfidf.jsonl  # fără diacritice, capcane
python scripts/analyze_errors.py <predicții>    # greșeli comune cu Opus, offensive/hate_speech, predicție selectivă
```

Dați mereu `--disagreements`: fără el, scriptul suprascrie `data/annotation/disagreements.jsonl`. Fiecare experiment
primește un rând în `results/results.csv`, unde primul rând e scorul lui Opus, ca reper.

Reguli:
- Setările se aleg pe o parte din `train` ținută deoparte, grupată după postare: cele 100 de comentarii din `dev`
  sunt prea puține ca să aleagă singure, așa că doar confirmă. `test` și `audit` se rulează doar la final.
- Fiecare experiment se rulează cu 3 seed-uri și se raportează media: pe 450 de comentarii, o diferență sub 2–3
  puncte poate fi întâmplătoare.

## Format

```json
{"id": "ig_f86bb5029638", "platform": "instagram", "text": "Yesssss 🔥", "post_hash": "a180d269267a", "author_hash": "6a8df99d36f9", "parent_id": null, "is_reply": false, "created_at": "2026-03-13T18:13:08Z", "like_count": 15, "reply_count": 0, "contains_mention": false, "contains_link": false}
```

## Teste

```bash
pytest
```
