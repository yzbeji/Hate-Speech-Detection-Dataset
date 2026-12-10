# Raport de etichetare: adnotare umană și cu modele de limbaj pe comentarii în limba română

Acest raport descrie cum au fost etichetate cele 8.708 comentarii din `data/comments.jsonl`, cum se compară
etichetele a două modele de limbaj (Claude Sonnet 5.5 și Claude Opus 5.5) cu cele ale unui adnotator uman și ce
arată această comparație despre sarcina de etichetare. Setul etichetat este `data/comments_labeled.jsonl`.

## Rezumat

- **550 de comentarii au fost etichetate manual**, iar **8.158 de Claude Opus 5.5**, după un ghid scris pe baza
  etichetelor umane.
- Pe 450 de comentarii etichetate manual și păstrate pentru testare, **Opus a fost de acord cu adnotatorul în
  75,1% din cazuri** (κ Cohen = 0,62), iar **Sonnet 5.5 în 69,8%** (κ = 0,53). Opus a fost mai bun la toate
  măsurile și la toate clasele.
- O **verificare pe 100 de comentarii alese aleatoriu dintre cele etichetate de Opus** a dat 76% acord
  (κ = 0,55), deci performanța se menține pe distribuția reală a datelor.
- **Încrederea declarată de Opus este informativă**: când a marcat o etichetă ca `sure`, adnotatorul a fost de
  acord în 86% din cazuri; când a marcat-o ca `unsure`, doar în 43%.
- **Granița dintre `offensive` și `hate_speech` este o linie fină, atât pentru oameni, cât și pentru modele.**
  Este principala sursă de dezacord dintre adnotator și ambele modele, dar și dintre cele două lecturi ale
  aceluiași adnotator, făcute la momente diferite. Se concentrează pe comentariile care sunt în același timp
  insultătoare și ostile politic, care se potrivesc ambelor etichete. Variația pe această graniță este o
  proprietate normală a sarcinii, nu o greșeală a adnotatorului sau a modelului.

## 1. Etichete

Trei etichete, definite în [annotation-guidelines.md](annotation-guidelines.md):

| Etichetă | Semnificație (pe scurt) |
|---|---|
| `neutral` | fără ostilitate: susținere, întrebări, argumente, glume, exclamații vulgare fără țintă |
| `offensive` | limbaj explicit jignitor față de oricine: insulte, termeni injurioși, vulgarități sexuale adresate cuiva, amenințări, ironie macabră |
| `hate_speech` | ostilitate sau dispreț față de o colectivitate sau o figură publică (politicieni, partide, instituții, un popor, o tabără ideologică), chiar și fără insulte |

Reguli de prioritate: disprețul față de un întreg popor, o națiune sau o etnie este `hate_speech` chiar dacă
conține insulte; altfel, o insultă explicită face comentariul `offensive`, chiar și când vizează un politician;
altfel, ostilitatea față de o colectivitate este `hate_speech`; orice altceva este `neutral`.

**Sfera etichetei `hate_speech`.** O mare parte din literatura de specialitate, precum și
[propunerea inițială a setului](data-proposal.md), restrâng discursul instigator la ură la atacurile asupra
grupurilor definite printr-o caracteristică protejată (etnie, orientare sexuală, gen, religie). După adnotarea
unui prim eșantion, am adoptat o sferă mai largă, care include și ostilitatea față de actori politici și
instituții, deoarece acest tip de conținut predomină în comentariile colectate și este relevant pentru moderare.
Definițiile finale au fost rafinate iterativ pe comentariile de dezvoltare adnotate, o practică obișnuită în
proiectele de adnotare, și validate de adnotator înainte de etichetarea cu modelul. Câmpul `target` păstrează
informația necesară pentru a obține definiția restrânsă (secțiunea 7).

## 2. Metodă

```
8.708 comentarii
 ├─ 550 etichetate manual (eșantion stratificat)
 │   ├─ 100 dezvoltare → folosite la scrierea ghidului
 │   └─ 450 test       → Sonnet vs Opus, verificare oarbă
 └─ 8.158 rămase ── etichetate de Opus 5.5 ── 100 aleatorii → verificare umană
```

**Eșantionare.** Discursul instigator la ură este rar, așa că un eșantion aleatoriu ar conține puține exemple.
Comentariile au fost împărțite după cuvinte-cheie în trei straturi (mențiuni ale unui grup vizat / insulte și
vulgarități / altele) și eșantionate în proporții aproximativ egale (`scripts/select_manual_sample.py`).
Straturile nu au fost vizibile adnotatorului. Ca urmare, setul manual conține mai multe comentarii jignitoare și
ostile decât setul complet.

**Etichetare manuală.** Adnotatorul a etichetat 550 de comentarii eșantionate într-o pagină web
(`scripts/build_labeling_page.py`), văzând comentariul-părinte pentru răspunsuri, dar nu și stratul.

**Împărțirea dezvoltare/test.** Cele 550 au fost împărțite, stratificat după etichetă, în 100 de comentarii de
dezvoltare și 450 de test (împărțire aleatorie reproductibilă, seed 42). Ghidul a fost scris doar pe baza
comentariilor de dezvoltare; comentariile de test nu au fost folosite niciodată pentru a scrie reguli sau a alege exemple.

**Etichetarea cu modele.** Fiecare model a rulat ca sub-agent Claude Code care a citit ghidul și un lot de 150
de comentarii și a returnat pentru fiecare o etichetă și o țintă. Agenții nu au avut acces la etichetele umane.
Pentru cele 8.158 de comentarii rămase, Opus a returnat în plus `confidence: sure | unsure`. Ghidul este scris în
engleză, limba în care a fost dat modelelor.

**Verificare oarbă.** Cele 191 de comentarii de test la care cel puțin un model nu a fost de acord cu
adnotatorul i-au fost arătate din nou adnotatorului, amestecate și fără nicio etichetă vizibilă, și au fost
etichetate de la zero. Noua etichetă a devenit eticheta de referință finală; prima este păstrată ca
`label_initial` în `data/annotation/manual_labels.jsonl`.

**Verificare finală.** 100 de comentarii au fost extrase aleatoriu, în mod reproductibil (seed 2026), dintre
cele 8.158 etichetate de Opus și etichetate orb de adnotator.

## 3. Sonnet vs Opus pe setul de test

450 de comentarii de test; referința = etichetele umane.

| Model | Referință | Acuratețe | Macro-F1 | κ Cohen |
|---|---|---|---|---|
| Sonnet 5.5 | etichetele umane inițiale | 64,0% | 0,59 | 0,43 |
| Opus 5.5 | etichetele umane inițiale | 68,9% | 0,66 | 0,52 |
| Sonnet 5.5 | după verificare | 69,8% | 0,67 | 0,53 |
| **Opus 5.5** | **după verificare** | **75,1%** | **0,73** | **0,62** |

F1 pe clasă, după verificare:

| Model | neutral | offensive | hate_speech |
|---|---|---|---|
| Sonnet 5.5 | 0,78 | 0,70 | 0,52 |
| Opus 5.5 | 0,84 | 0,77 | 0,59 |

Matricea de confuzie pentru Opus, după verificare (rânduri = adnotator, coloane = Opus):

| | neutral | offensive | hate_speech |
|---|---|---|---|
| **neutral** | 158 | 2 | 31 |
| **offensive** | 12 | 109 | 17 |
| **hate_speech** | 17 | 33 | 71 |

Cele două modele au fost de acord între ele mai des (78,9%, κ = 0,67) decât oricare dintre ele cu adnotatorul.
Opus a fost ales pentru etichetarea restului datelor.

## 4. Verificarea oarbă

Din cele 191 de dezacorduri, etichetând din nou fără să vadă nicio etichetă, adnotatorul:

| Rezultat | Număr |
|---|---|
| a confirmat eticheta inițială (modelul în dezacord a greșit) | 132 (69%) |
| a revizuit-o la eticheta dată de ambele modele | 26 |
| a revizuit-o la eticheta lui Opus | 11 |
| a revizuit-o la eticheta lui Sonnet | 8 |
| a ales o a treia etichetă (nici cea inițială, nici a unui model) | 14 |

Eticheta umană inițială a fost confirmată în aproximativ două treimi din dezacorduri, ceea ce arată că
etichetele manuale sunt în mare parte stabile. Aproximativ un sfert au fost revizuite după o a doua lectură,
independentă, rezultatul firesc al unei runde de verificare, care îmbunătățește setul de referință. Cele 14
comentarii care au primit o a treia etichetă sunt cu adevărat ambigue. Revizuirile au mers mai ales spre
`hate_speech` (19 de la `offensive`, 12 de la `neutral`): la a doua lectură, adnotatorul a pus mai mult accent pe
intenția ostilă a comentariului.

**Observație.** Au fost reverificate doar dezacordurile. Comentariile la care adnotatorul și modelele au fost de
acord nu au fost reverificate, așa că o eventuală eroare comună rămâne în referință. Din acest motiv, scorurile de
după verificare sunt optimiste; scorurile de dinainte sunt o limită inferioară, iar verificarea finală
(secțiunea următoare) oferă estimarea cea mai corectă.

## 5. Verificarea finală a etichetelor Opus

100 de comentarii etichetate de Opus, alese aleatoriu și etichetate orb de adnotator:

| Măsură | Valoare |
|---|---|
| Acuratețe | 76% |
| Macro-F1 | 0,64 |
| κ Cohen | 0,55 |

| | Precizie | Recall | F1 |
|---|---|---|---|
| neutral | 0,83 | 0,98 | 0,90 |
| offensive | 0,44 | 0,47 | 0,45 |
| hate_speech | 0,80 | 0,44 | 0,57 |

Matricea de confuzie (rânduri = adnotator, coloane = Opus):

| | neutral | offensive | hate_speech |
|---|---|---|---|
| **neutral** | 57 | 0 | 1 |
| **offensive** | 6 | 7 | 2 |
| **hate_speech** | 6 | 9 | 12 |

Acuratețea este aceeași ca pe setul de test, dar scorurile pe clasele rare se bazează pe puține exemple
(15 `offensive` și 27 `hate_speech` după adnotator), așa că au o incertitudine de aproximativ ±10 puncte.

În verificarea finală, Opus este **prudent cu `hate_speech`**: când folosește eticheta, are de obicei dreptate
(12 din 15), dar găsește mai puțin de jumătate din comentariile pe care adnotatorul le consideră
`hate_speech`. Aproape niciodată nu etichetează greșit un comentariu neutru.

### Încrederea modelului

| Încrederea lui Opus | Comentarii | Adnotatorul a fost de acord |
|---|---|---|
| `sure` | 77 | 66 (86%) |
| `unsure` | 23 | 10 (43%) |

Încrederea declarată de model separă etichetele de încredere de cele îndoielnice. Pe întregul set, Opus a marcat
2.687 din 8.158 de etichete (33%) ca `unsure`: 22% dintre etichetele `neutral`, 44% dintre `offensive` și 68%
dintre `hate_speech`.

## 6. Granița dintre offensive și hate_speech

Toate măsurătorile indică același loc:

- este cea mai mare celulă din afara diagonalei pentru Opus pe setul de test (33 de comentarii `hate_speech`
  după adnotator, etichetate `offensive`) și în verificarea finală (9);
- este cel mai frecvent tip de schimbare la verificarea oarbă (27 din 59 de etichete revizuite);
- Opus are cea mai mică încredere la `hate_speech` (68% `unsure`).

Tiparul cel mai clar îl reprezintă **insultele adresate politicienilor**. Aceste comentarii combină două
proprietăți pe care ghidul le atribuie unor etichete diferite: o insultă explicită (`offensive`) și ostilitate
față de un actor politic (`hate_speech`). Ghidul rezolvă conflictul printr-o regulă de prioritate (regula 2:
insulta are prioritate). Opus aplică regula literal; adnotatorul pune mai mult accent pe intenția de ansamblu a
comentariului. Nici cele două modele nu sunt de acord între ele în aceste cazuri (exemple din setul de test):

| Comentariu | Adnotator | Opus | Sonnet |
|---|---|---|---|
| „Mucusor este o marioneta sorosista. Nu pot sa accept ca suntem în continuare conduși de aceeași hoți.” | hate_speech | offensive | hate_speech |
| „Sclavule pleaca ,Romania nu este o jucarie,ca jucaria copiilor tai.” | hate_speech | offensive | hate_speech |
| „Asta vor să bage țara în ruină PSD si AUR hoți nenorociți și escrocii!” | hate_speech | offensive | offensive |

Ambele lecturi sunt justificate. Un model care aplică reguli rezolvă astfel de cazuri mecanic, în timp ce un
cititor uman percepe un comentariu care este în același timp insultător și ostil politic în primul rând ca
ostilitate politică. Aceasta sugerează că, pentru acest tip de conținut, regula de prioritate ar putea fi
reconsiderată într-o versiune viitoare a ghidului. Alte două dificultăți recurente:

- **Ostilitate implicită față de un grup.** Comentariile fără insulte pot exprima totuși ostilitate, iar
  cititorii apreciază diferit cât de puternică este. „Nu trebuie sa se expună lgbt istii pe mass media si sa
  afecteze copiii” a fost `offensive` pentru adnotator și pentru Sonnet, dar `hate_speech` pentru Opus.
- **Comentarii scurte sau dependente de context.** Opus vede uneori ostilitate în comentarii care, în context,
  sunt neutre, de exemplu „Mai ai vreun sustinator din cei 6 milioane care te au votat?” sau
  „Huaaa huaaa huaaa💀😠”, ambele `neutral` pentru adnotator și pentru Sonnet și `hate_speech` pentru Opus.
  Comentariul-părinte ajută, dar postarea în sine (imagine sau video) nu a fost disponibilă.

### O dificultate comună

Granița este prin natura ei neclară, iar acest lucru se vede la fel în etichetele umane și în cele ale modelelor:

- **Adnotatorul uman.** Comentariile de test disputate au fost etichetate de două ori de același adnotator, în
  două sesiuni separate, fără a vedea eticheta anterioară. 59 din cele 191 de etichete s-au schimbat între cele
  două lecturi, iar cea mai frecventă schimbare (27 de cazuri) a mutat un comentariu peste granița
  `offensive` / `hate_speech`; 14 comentarii au primit trei etichete diferite. O astfel de variație la același
  adnotator este o parte normală a adnotării umane, mai ales pentru categorii subiective: același cititor poate
  pune accentul diferit pe insultă sau pe intenția ostilă a unui comentariu de la o lectură la alta.
- **Modelele.** Opus și Sonnet fac cele mai multe greșeli pe aceeași graniță (secțiunea 3), nu sunt de acord nici
  între ele aici (exemplele de mai sus), iar Opus marchează două treimi dintre etichetele `hate_speech` ca
  `unsure`. Acestea sunt cazurile în care este de așteptat ca un model să aibă dificultăți, de vreme ce nici un
  singur cititor uman nu le etichetează constant.

Altfel spus, dezacordul concentrat pe această graniță reflectă cât de ambiguu este conținutul, nu neatenția
adnotatorului sau o slăbiciune anume a modelelor. Multe comentarii pot primi în mod legitim ambele etichete, iar
orice etichetare a lor, umană sau automată, presupune o judecată de valoare.

## 7. Setul final

`data/comments_labeled.jsonl`: toate câmpurile din `comments.jsonl`, plus `label`, `target`, `label_source`
(`manual` | `opus-5.5`) și `label_confidence` (`sure` | `unsure`, doar pentru etichetele Opus).

| Etichetă | Total | Manual | Opus |
|---|---|---|---|
| neutral | 5.683 (65,3%) | 236 | 5.447 |
| offensive | 1.580 (18,1%) | 171 | 1.409 |
| hate_speech | 1.445 (16,6%) | 143 | 1.302 |
| **total** | **8.708** | **550** | **8.158** |

**Țintele etichetei `hate_speech`.** Câmpul `target` arată spre cine este îndreptată ostilitatea. Pentru cele
1.302 etichete `hate_speech` date de Opus:

| Țintă | Etichete |
|---|---|
| grupuri politice (`group:political`) | 527 |
| persoane (`person`) | 348 |
| grupuri definite printr-o caracteristică protejată (LGBT 103, romi 98, alte grupuri etnice 36, grupuri religioase 30, evrei 15) | 282 |
| altele (de exemplu `group:romanians`, alte grupuri) | 145 |

Ostilitatea politică este categoria cea mai mare, reflectând temele politice ale multor postări colectate, iar
282 de etichete privesc grupuri protejate. Deoarece ținta este înregistrată pentru fiecare etichetă, setul
permite ambele definiții: eticheta largă `hate_speech` folosită aici și definiția restrânsă, bazată pe
caracteristici protejate, obișnuită în literatura de specialitate, obținută prin filtrare după `target`.

## 8. Limite

- **Un singur adnotator uman.** Acordul dintre doi adnotatori umani, plafonul firesc pentru scorurile modelelor,
  nu este cunoscut; cele 14 comentarii care au primit trei etichete diferite arată că unele cazuri sunt intrinsec
  ambigue.
- **Fără contextul postării.** Etichetele au fost atribuite doar pe baza textului comentariului și a
  comentariului-părinte.

## Reproducere

| Pas | Script / fișier |
|---|---|
| Eșantionul pentru etichetarea manuală | `scripts/select_manual_sample.py` → `data/annotation/manual_15pct_selection.csv` |
| Paginile de etichetare | `scripts/build_labeling_page.py` |
| Etichetele umane | `data/annotation/manual_15pct_labels.json`, `manual_labels.jsonl` |
| Etichetele modelelor pe setul de test | `data/annotation/llm/test_sonnet.jsonl`, `test_opus.jsonl` |
| Evaluarea | `python scripts/evaluate_llm_labels.py --model sonnet data/annotation/llm/test_sonnet.jsonl --model opus-5.5 data/annotation/llm/test_opus.jsonl` |
| Verificarea oarbă | `data/annotation/adjudication_selection.csv`, `adjudication_labels.json` |
| Verificarea finală | `data/annotation/audit_selection.csv`, `audit_labels.json` |
| Unirea etichetelor | `scripts/merge_labels.py` (are nevoie de ieșirile brute ale lui Opus, care nu sunt în git) |
