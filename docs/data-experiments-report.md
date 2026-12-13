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
