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
