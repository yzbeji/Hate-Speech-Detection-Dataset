# Sarcini pentru Persoana 2

Partea de modele (Persoana 1) este gata: [modeling-report.md](modeling-report.md). Concluzia ei principală îți
stabilește direcția: **modelele învață să-l imite pe Opus, cu tot cu greșelile lui, iar trucurile de model nu trec de
acest plafon.** Limita este informația din etichete. Experimentele tale lucrează exact pe etichete, deci aici sunt cele
mai mari câștiguri posibile.

## 1. Pregătire

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[models]"
python scripts/make_splits.py          # scrie data/splits/ (nu e în git)
```

După prima descărcare a unui model, rulează cu `HF_HUB_OFFLINE=1` (PowerShell: `$env:HF_HUB_OFFLINE = "1"`); altfel
Hugging Face răspunde `429 Too Many Requests` în timpul antrenării. Citește secțiunile 2 și 7 din raport înainte de
orice experiment.

## 2. Reguli (aceleași ca la Persoana 1)

- Toate experimentele extind `scripts/train_transformer.py` cu o opțiune nouă, care implicit nu schimbă nimic.
- Setările se aleg pe zecimea de validare din `train` (grupată după postare, deja făcută de `split_train`), niciodată
  pe `test` sau `audit`.
- Fiecare variantă: **3 seed-uri** (`--seed 1/2/3`), fișierele în `results/predictions/`, câte un rând per seed în
  `results/results.csv` cu `person = P2`.
- Comparația cu varianta de bază: interval de încredere, pe test și **pe distribuția reală**:
  `python scripts/compare_models.py --a <ale tale...> --b results/predictions/bert-base-romanian-cased-v1_s1.jsonl ... --reweight`.
- **Atenție:** validarea are etichete Opus. O variantă care corectează greșelile lui Opus poate părea mai slabă pe
  validare și mai bună pe etichete umane (exemplul ponderilor pe clase, raportul, secțiunea 4). Raportează oricum
  toate variantele pe test.
- Aceeași variantă rulată de două ori variază cu ~1 punct. Diferențele sub 2 puncte nu sunt concludente.

## 3. Experimente

### 3.1 Doar etichetele sigure

Opus a marcat fiecare etichetă cu `confidence` = `sure` / `unsure` (doar în `train`). Opțiune nouă, de exemplu
`--only-sure`: păstrează din partea de antrenare doar rândurile `sure` (validarea rămâne aceeași). Întrebare: e mai
bine cu mai puține date, dar mai curate? Atenție: `hate_speech` are cele mai multe etichete `unsure` (68%), deci
filtrul îl lovește cel mai tare; raportează și F1 pe `hate_speech`.

### 3.2 Comentariul-părinte ca context

Multe comentarii sunt răspunsuri („Exact!”, „Și tu la fel”), iar eticheta depinde de comentariul la care răspund
(`parent_text`). Opțiune nouă, de exemplu `--context`: tokenizorul primește perechea `(parent_text, text)`, adică
`tokenizer(parents, texts, truncation="only_first", ...)` în `encode`. Raportează separat scorul pe comentariile care
au părinte.

### 3.3 Etichete greșite (cleanlab)

1. Probabilități „din afară” pentru fiecare comentariu din `train`: 5 runde grupate după postare, modelul antrenat pe
   4/5 prezice restul.
2. `cleanlab.filter.find_label_issues(labels, probs)` găsește etichetele probabil greșite.
3. Uită-te manual la 50 dintre ele: sunt chiar greșite?
4. Antrenează fără ele (sau cu eticheta prezisă) și compară.

Leagă rezultatul de secțiunea 4 din raport, „Unde greșesc modelele”: 61% dintre greșelile lui BERT sunt și ale lui Opus.

### 3.4 Etichete umane față de etichete Opus

Cele 450 de comentarii de test au și etichetă umană, și etichetă Opus (`data/annotation/llm/test_opus.jsonl`; cele
100 din `dev` au doar etichetă umană). Experiment curat: validare încrucișată în 5 runde pe cele 450, antrenând o dată
pe etichetele umane și o dată pe cele Opus ale acelorași comentarii, mereu evaluat pe etichetele umane. Aceeași
cantitate de date, profesor diferit: cât valorează o etichetă umană față de una Opus?

Este o analiză separată: folosește comentariile de test la antrenare (în interiorul validării încrucișate), deci
modelele de aici nu se compară cu scorurile pe test ale celorlalte modele. Pot porni de la BERT deja adaptat pe
`train` sau de la BERT-ul original; scrie clar care variantă.

### 3.5 LLM-uri deschise cu LoRA (Qwen3 1,7B față de 8B)

Codul este gata și verificat pe un set mic (opțiunea `--lora`: model cuantizat pe 4 biți + LoRA de rang 16). Modelele
sunt deja descărcate pe calculatorul Persoanei 1 (RTX 4060 Ti, 16 GB).

```bash
python scripts/train_transformer.py --model Qwen/Qwen3-1.7B-Base --lora 16 --lr 1e-4 --batch-size 16 --epochs 2 --seed 1 --out results/predictions/qwen3-1.7b-lora_s1.jsonl
python scripts/train_transformer.py --model Qwen/Qwen3-8B-Base   --lora 16 --lr 1e-4 --batch-size 16 --epochs 2 --seed 1 --out results/predictions/qwen3-8b-lora_s1.jsonl
```

- Aceeași familie, deci diferă doar mărimea. Întrebări: câștigă modelul mare pe `hate_speech`, unde contează
  cunoștințele despre politicieni și context? Greșește în aceleași locuri ca Opus (`scripts/analyze_errors.py`)?
- 8B durează mult mai mult; rulează întâi 1,7B cu 3 seed-uri, apoi 8B cu cel puțin un seed.
- Secțiunea de metodă, gata scrisă, e mai jos (anexa); adaug-o în raport cu rezultatele tale.

## 4. Analize comune

Pentru cel mai bun model al tău:

```bash
python scripts/analyze_errors.py <predicții>                  # greșeli comune cu Opus, offensive/hate, predicție selectivă
python scripts/robustness.py tu=<predicții,...> bert=results/predictions/bert-base-romanian-cased-v1_rerun_s1.jsonl,...   # fără diacritice, capcane
```

## 5. Ce predai

- predicțiile în `results/predictions/`, rândurile în `results/results.csv`;
- o secțiune în [modeling-report.md](modeling-report.md) (sau un raport separat, în același stil), cu explicația
  fiecărei metode (cum funcționează, pe înțelesul cuiva care nu a lucrat cu ea) și rezultatele, inclusiv cele negative.

## Anexă: metoda LoRA, pentru raport

**Ce sunt.** Modelele de limbaj mari (LLM) de tipul GPT sunt *decodere*: citesc textul de la stânga la dreapta și sunt
pre-antrenate să prezică următorul cuvânt, pe volume de text mult mai mari decât BERT. Familia **Qwen3** este
pre-antrenată pe 119 limbi, inclusiv româna; mărimile folosite: 1,7 și 8 miliarde de parametri (de aproximativ 14 și
66 de ori mai mari decât BERT pentru română).

**Cum clasifică.** După ce citește tot comentariul, ultimul token „a văzut” tot textul; vectorul lui intră într-un
strat de clasificare nou, cu trei ieșiri, ca la BERT.

**De ce nu se antrenează tot modelul.** Un model de 8 miliarde de parametri nu încape în 16 GB pentru antrenare
completă. Două tehnici rezolvă problema (QLoRA):
- **cuantizarea pe 4 biți**: ponderile modelului sunt păstrate pe 4 biți în loc de 16 (de 4 ori mai puțină memorie) și
  rămân înghețate;
- **LoRA** (*Low-Rank Adaptation*): lângă fiecare matrice de ponderi se adaugă două matrice mici (rang 16), al căror
  produs este o „corecție” a ponderilor originale. Se antrenează doar aceste corecții și stratul de clasificare:
  aproximativ 1% din parametri la modelul de 1,7 miliarde (17 milioane).

**Setări.** Rata de învățare 1·10⁻⁴ (mai mare decât la BERT, pentru că se antrenează mult mai puțini parametri), loturi
de 16, 2 epoci, păstrând epoca cea mai bună pe validare.
