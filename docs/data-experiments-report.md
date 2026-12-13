# Experimente pe date (Persoana 2)

Continuă [modeling-report.md](modeling-report.md) și folosește aceleași seturi de date și același baseline.

## 1. Antrenare doar pe etichetele sigure

**Metoda.** Opus a marcat fiecare etichetă cu `sure` sau nu, după cât de sigur a fost. Am făcut fine-tuning pe BERT
românesc doar pe comentariile `sure`: 4.586 în loc de 7.009. Validarea și testul au rămas neschimbate. Ne așteptam ca
etichetele sigure să fie mai corecte (mai puțin label noise), deci modelul să învețe mai bine.

**Rezultate** (media a trei seed-uri):

| | Baseline | Doar `sure` |
|---|---|---|
| Test, macro-F1 | 0,675 | 0,679 |
| Test, distribuția reală, macro-F1 | 0,685 | 0,678 |
| Audit, macro-F1 | 0,645 | 0,620 |
| Test, precision `hate_speech` | 63% | 72% |
| Test, recall `hate_speech` | 46% | 43% |

**Concluzie.** Scorul general nu s-a schimbat clar. Diferența de macro-F1 pe test este +0,004, cu 95% bootstrap
confidence interval [−0,019; +0,027], iar pe distribuția reală −0,007 [−0,035; +0,020]. Ambele intervale conțin 0, deci
nu putem spune care variantă e mai bună.

Modelul a prezis `hate_speech` mai rar: precision a crescut, dar recall a scăzut puțin. O explicație posibilă este că
filtrarea a redus ponderea comentariilor `hate_speech` din antrenare de la 16% la 8%.

## 2. Comentariul-părinte ca context

**Metoda.** Multe comentarii sunt răspunsuri, iar sensul lor poate depinde de comentariul la care răspund (părintele).
BERT primește acum ambele texte, `[CLS] părinte [SEP] răspuns [SEP]`, și etichetează doar răspunsul. Dacă nu există
părinte, prima parte rămâne goală. Textele prea lungi sunt scurtate cu `longest_first`, adică din cel mai lung dintre
ele: `only_first` dă eroare când răspunsul singur depășește limita de 256 de tokeni.

Au părinte 2.466 din cele 8.058 de comentarii din `train` și 149 din cele 450 de test. Efectul se poate vedea mai ales
pe acestea 149, deci raportăm scorul și separat, doar pe ele.

**Rezultate** (macro-F1, media a trei seed-uri):

| | Baseline | Cu părinte | Diferență, 95% bootstrap CI |
|---|---|---|---|
| Test (450) | 0,675 | 0,680 | +0,004 [−0,016; +0,023] |
| Test, distribuția reală | 0,685 | 0,706 | +0,020 [−0,002; +0,043] |
| Doar răspunsurile (149) | 0,684 | 0,671 | −0,014 [−0,058; +0,029] |
| Doar cele fără părinte (301) | 0,653 | 0,660 | +0,007 [−0,015; +0,028] |
| Audit (100) | 0,645 | 0,641 | – |

Pentru `hate_speech`, pe test, recall a crescut de la 46% la 50%, iar precision a scăzut de la 63% la 61%.

**Concluzie.** Nu am găsit dovezi că părintele ajută modelul. Pe distribuția reală scorul este mai mare, dar intervalul
conține 0, deci diferența poate fi întâmplătoare. În plus, dacă părintele ar ajuta, câștigul ar trebui să apară pe
răspunsuri, singurele comentarii unde modelul vede un părinte, iar acolo scorul nu a crescut. Cu doar 149 de răspunsuri,
nu putem exclude un efect mic, într-un sens sau în celălalt.

## 3. Etichete umane față de etichete Opus

**Metoda.** Cele 450 de comentarii de test au și etichetă umană, și etichetă Opus, iar cele două diferă la 112 dintre
ele. Antrenăm două modele BERT pe aceleași comentarii, unul cu etichetele umane și unul cu cele Opus, și le evaluăm pe
amândouă față de etichetele umane. Diferă doar „profesorul”.

Folosim 5-fold cross-validation: în fiecare rundă, modelele învață din 360 de comentarii și prezic restul de 90, pe care
nu le-au văzut. Comentariile de la aceeași postare rămân în același grup. Numărul de epoci (10) este fixat dinainte,
pentru că datele sunt prea puține pentru un set de validare.

**Atenție**. De obicei, setul de test este folosit doar la evaluare. Aici, modelele învață chiar din el, pentru că doar aceste 450 de comentarii au ambele tipuri de etichete. În plus, învață din 360 de comentarii, nu din 7.009. De aceea, comparăm cele două modele doar între ele, nu cu modelele din celelalte experimente.

**Rezultate** (media a trei seed-uri):

| | Învățat de la om | Învățat de la Opus | Diferență, 95% bootstrap CI |
|---|---|---|---|
| Test, macro-F1 | 0,652 | 0,621 | +0,031 [−0,009; +0,071] |
| Test, distribuția reală, macro-F1 | 0,634 | 0,598 | +0,036 [−0,010; +0,081] |
| Test, precision `hate_speech` | 57% | 52% | – |
| Test, recall `hate_speech` | 62% | 48% | – |

Modelul învățat de la om a avut scorul mai mare la toate cele trei seed-uri (0,654 / 0,643 / 0,659 față de 0,612 /
0,624 / 0,628).

Fiecare model se potrivește mai bine cu profesorul lui (macro-F1 pe aceleași predicții):

| Evaluat față de | Învățat de la om | Învățat de la Opus |
|---|---|---|
| etichetele umane | **0,652** | 0,621 |
| etichetele Opus | 0,598 | **0,659** |

**Concluzie.** Modelul învățat de la om a obținut un scor mai mare, dar intervalul conține 0, deci nu putem spune sigur
că este mai bun. În cele trei rulări a găsit mai mult din `hate_speech`-ul real, fără să piardă din precision. Direcția
sugerează că sursa etichetelor contează și că ar merita etichetate manual mai multe comentarii, începând cu cele unde
Opus greșește probabil.

**Limită.** Omul care a etichetat datele de antrenare a etichetat și testul, deci primul model are un avantaj: a învățat
felul de a judeca al aceleiași persoane. Rezultatul nu arată că oamenii etichetează în general mai bine decât Opus.

## 4. Găsirea etichetelor greșite

**Metoda.** Căutăm etichetele Opus care sunt probabil greșite, în patru pași:

1. **Predicții out-of-fold.** Împărțim cele 8.058 de comentarii din `train` în 5 grupuri, după postare. Fiecare grup este
   etichetat de un BERT antrenat pe celelalte 4, deci fiecare comentariu este judecat de un model care nu l-a văzut.
   Altfel, modelul ar putea repeta din memorie eticheta primită. Facem media probabilităților a trei seed-uri.
2. **Confident learning** (metoda din spatele bibliotecii cleanlab, scrisă direct în `scripts/find_label_issues.py`).
   Fiecare clasă are un prag: probabilitatea medie pe care i-o dă modelul pe comentariile cu acea etichetă. Un
   comentariu este suspect dacă modelul trece pragul pentru altă clasă decât cea dată de Opus.
3. **Verificare manuală.** Un membru al echipei a etichetat 50 de comentarii suspecte, alese aleatoriu, fără să vadă
   eticheta lui Opus sau pe cea a lui BERT.
4. **Antrenare fără cele suspecte.** Validarea și testul rămân neschimbate.

**Etichetele suspecte.** Sunt 986 (12,2%):

| Eticheta Opus | Suspecte | Pondere |
|---|---|---|
| `neutral` | 380 din 5.378 | 7% |
| `offensive` | 270 din 1.393 | 19% |
| `hate_speech` | 336 din 1.287 | 26% |

Opus însuși nu fusese sigur la 67% dintre ele, față de 33% din toate comentariile.

**Verificarea manuală** a celor 50:

| Adnotatorul este de acord cu | Comentarii | Eticheta Opus |
|---|---|---|
| Opus | 18 (36%) | corectă |
| BERT | 24 (48%) | greșită |
| niciunul | 8 (16%) | greșită |

Deci 32 din 50 (64%) erau greșite, cu un interval de încredere de 95% între 50% și 76%.

**Antrenarea fără comentariile suspecte** (6.129 în loc de 7.009, media a trei seed-uri):

| | Baseline | Fără suspecte | Diferență, 95% bootstrap CI |
|---|---|---|---|
| Test, macro-F1 | 0,675 | 0,678 | +0,003 [−0,015; +0,020] |
| Test, distribuția reală, macro-F1 | 0,685 | 0,690 | +0,005 [−0,013; +0,025] |
| Audit, macro-F1 | 0,645 | 0,664 | – |
| Test, precision `hate_speech` | 63% | 62% | – |
| Test, recall `hate_speech` | 46% | 48% | – |

**Concluzie.** Metoda găsește multe etichete greșite, dar eliminarea lor nu a schimbat clar scorul: ambele intervale
conțin 0. Explicații posibile: aproximativ o treime dintre comentariile eliminate aveau etichete bune, iar metoda nu vede
cazurile în care BERT greșește la fel ca Opus. În loc de ștergere, comentariile ar putea fi reetichetate. Eticheta
propusă de BERT ar fi corectă doar în aproximativ jumătate din cazuri, deci ar trebui reetichetate de oameni: 986 de
comentarii în loc de 8.058.

**Limite.** Verificarea reflectă judecata unei singure persoane, pe 50 de comentarii. Nu am verificat și comentarii
nesuspecte, deci nu știm cu cât este mai mare rata greșelilor la cele suspecte. Modelul care caută greșelile nu vede
comentariul-părinte, pe care Opus îl vedea.
