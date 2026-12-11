# Raport de clasificare: cât din judecata lui Opus poate învăța un model mic

> **Partea Persoanei 1 este completă.** Rămân deschise experimentele Persoanei 2 (secțiunea 6).

Acest raport descrie modelele de clasificare antrenate pe setul etichetat `data/comments_labeled.jsonl` (vezi
[labeling-report.md](labeling-report.md)): cum funcționează fiecare, cum au fost evaluate și ce arată rezultatele.

## Rezumat

- **94% dintre etichete (8.158 din 8.708) sunt date de Claude Opus 5.5**, care este de acord cu adnotatorul uman în
  aproximativ 75% din cazuri. Orice model antrenat pe ele învață, de fapt, să-l imite pe Opus. Întrebarea proiectului
  este cât din această judecată poate prelua un model mic, care rulează gratuit. Evaluarea se face numai pe etichete umane.
- **BERT pentru română** (124 de milioane de parametri, antrenat în câteva minute pe o placă RTX 4060 Ti) obține
  **macro-F1 0,675** pe test, aproximativ **92% din scorul lui Opus (0,734)**. Pe distribuția reală a comentariilor
  (testul reponderat, secțiunea 5.4) distanța crește: **0,685 față de 0,770**. Pe comentariile obișnuite, fără cuvinte
  urâte, înțelegerea contează mai mult, iar Opus are cel mai mare avantaj.
- Ordinea este **Opus > BERT pentru română > XLM-R ≈ TF-IDF**. Pe distribuția reală, avantajul lui BERT față de XLM-R
  (+4,1 puncte) și față de TF-IDF (+5,5) este semnificativ statistic.
- **Modelul mic îl imită pe Opus, cu tot cu greșelile lui.** BERT este de acord cu Opus în 79% din cazuri și cu omul în
  70%, iar 61% dintre greșelile lui sunt și greșeli ale lui Opus, de obicei cu aceeași etichetă greșită.
- **Aproape nimic din partea de model nu trece de acest plafon.** Prelucrarea textului pentru TF-IDF, rata de învățare,
  media seed-urilor, pragurile pe clasă, augmentarea și învățarea țintei rămân la ±1–2 puncte față de varianta de bază.
  Aceeași variantă, rulată a doua oară, variază cu 0,9 puncte.
- **Singura îmbunătățire clară: ponderile pe clase** (+3,4 până la +4,3 puncte pe distribuția reală). Opus etichetează
  prea rar `hate_speech`, iar BERT moștenește această prudență; ponderile o corectează parțial. **Pe validarea cu
  etichete Opus, aceeași variantă pare cea mai slabă**: alegerea modelelor după acordul cu Opus penalizează tocmai
  corectarea lui Opus. Învățarea țintei aduce un câștig mic, la limita semnificației, mai ales pe `hate_speech`.
- **Augmentarea: Claude scrie cele mai bune copii, dar nicio metodă nu ajută modelul.** Parafrazele lui Opus 5.5 păstrează
  cel mai bine sensul (fidelitate 0,93) și eticheta (87%); Opus a refuzat doar 6 din 2.453 de comentarii (0,24%), toate
  îndemnuri la violență sau insulte grave. Traducerea dus-întors pierde sensul („USR” → „aprod”, `@USER` pierdut în
  749 din 750 de copii). Copiile poartă însă aceleași etichete, deci nu aduc informație nouă.
- **Robustețe.** Lipsa diacriticelor nu schimbă scorul niciunui model. Pe propozițiile-capcană, modelele mici reacționează
  la cuvinte, nu la sens: condamnarea unei insulte („Nu e normal să le spui romilor «hoți»”) și negația („Nimeni nu
  merită să fie bătut pentru că e gay”) sunt etichetate drept ură.
- **Predicție selectivă: pe jumătatea de comentarii la care este cel mai sigur, BERT egalează scorul lui Opus.** Un
  sistem practic ar lăsa BERT să decidă cazurile clare și ar trimite restul la Opus sau la un om.
- **`hate_speech` este cea mai grea clasă pentru toate modelele**, iar granița `offensive` / `hate_speech` produce cele
  mai multe greșeli, inclusiv la Opus.
- **Un al doilea om este mai departe de primul adnotator decât Opus** (κ 0,35 față de 0,70, pe 151 de comentarii de
  test; secțiunea 5.6). Dezacordul ține de definiție: al doilea adnotator a folosit sensul obișnuit din literatură al
  discursului instigator la ură, nu definiția mai largă a proiectului. Scorurile măsoară deci cât de bine urmează
  modelele definiția proiectului.
- **Evaluarea este limita principală, nu modelele.** Testul are 450 de comentarii, auditul 100, iar etichetele de
  referință sunt ale unui singur adnotator. Diferențe sub 2–3 puncte nu se pot deosebi de zgomot.

## 1. Întrebarea

Etichetele lui Opus nu sunt adevărul, ci o aproximare a judecății umane, corectă în aproximativ trei sferturi din
cazuri. Un model antrenat pe ele are, în principiu, un plafon: imitația profesorului. Ne interesează:

1. cât de aproape de Opus ajunge un model mic, care poate rula local și gratuit;
2. ce tip de model învață cel mai bine din aceste etichete;
3. pe ce comentarii greșesc modelele și dacă greșesc acolo unde greșește și Opus.

## 2. Date și evaluare

### Împărțirea

`scripts/make_splits.py` împarte setul în patru fișiere. Fiecare comentariu ajunge în exact unul dintre ele.

| Fișier | Comentarii | neutral / offensive / hate_speech | Etichetă | Folosire |
|---|---|---|---|---|
| `train` | 8.058 | 5.378 / 1.393 / 1.287 | Opus | antrenare |
| `dev` | 100 | 45 / 33 / 22 | umană | verificare rapidă |
| `test` | 450 | 191 / 138 / 121 | umană | evaluare finală |
| `audit` | 100 | 58 / 15 / 27 | umană | evaluare finală |

- **`dev`** conține cele 100 de comentarii pe baza cărora a fost scris ghidul de etichetare dat lui Opus. De aceea
  nu este folosit pentru scorurile finale.
- **`test`** este un eșantion stratificat, cu mai multe comentarii jignitoare și ostile decât în realitate. Este un
  examen greu, concentrat pe cazurile dificile.
- **`audit`** conține 100 de comentarii alese aleatoriu dintre cele etichetate de Opus și etichetate apoi orb de
  adnotator. Arată distribuția reală a datelor, dar este mic. Aceste comentarii au fost **scoase din `train`**: altfel
  modelele ar fi văzut, la antrenare, comentariile pe care sunt apoi evaluate.

### Cum se aleg setările

Setările fiecărui model (de exemplu regularizarea sau epoca de oprire) se aleg pe o parte din `train` ținută
deoparte, **grupată după postare**. Toate comentariile unei postări sunt fie la antrenare, fie la validare, niciodată
în ambele. Comentariile de sub aceeași postare discută același subiect, iar fără grupare un model ar putea recunoaște
subiectul în locul tonului. Setul are 48 de postări, iar cea mai mare conține 14% din comentarii.

- Pentru TF-IDF se folosește **validarea încrucișată în 5 runde**: modelul se antrenează de 5 ori, de fiecare dată pe
  4/5 din date, și se evaluează pe restul.
- Pentru modelele neuronale, mai costisitoare, se ține deoparte **o zecime** din `train` (1.049 de comentarii), aceeași
  pentru toate modelele și toate seed-urile.

Scorurile de validare măsoară acordul cu Opus, nu cu omul (secțiunea 7). `dev` doar confirmă. Pe `test` și `audit`
sunt raportate toate variantele, dar alegerea dintre ele nu ține cont de aceste scoruri.

### Măsuri

- **Macro-F1.** Pentru fiecare clasă, F1 combină **precizia** (din comentariile puse de model în clasă, câte sunt
  corecte) și **recall-ul** (din comentariile care aparțin clasei, câte le găsește modelul). Macro-F1 este media celor
  trei valori, deci clasele rare contează la fel de mult ca `neutral`.
- **Seed-uri.** Modelele neuronale depind de inițializarea aleatorie, așa că fiecare este antrenat de 3 ori și se
  raportează media ± abaterea standard.
- **Intervale de încredere (bootstrap).** Pentru a compara două modele, comentariile setului de evaluare sunt
  reeșantionate cu întoarcere de 2.000 de ori, iar diferența de scor se calculează pe fiecare eșantion. 95% dintre
  aceste diferențe dau intervalul. Dacă intervalul conține 0, datele nu pot deosebi cele două modele
  (`scripts/compare_models.py`).

## 3. Metode

### 3.1 TF-IDF + regresie logistică

**Cum funcționează.** Textul este împărțit în bucăți de 2–5 caractere: „prost” devine „pr”, „pro”, „ros”, „ost”…
Fiecare bucată primește o pondere (**TF-IDF**): mai mare dacă apare des în comentariu, dar rar în restul setului.
Bucățile comune peste tot, ca „de”, contează puțin; cele rare și specifice contează mult. Comentariul devine astfel un
șir lung de numere, câte unul pentru fiecare bucată.

**Regresia logistică** învață pentru fiecare bucată cât „împinge” comentariul spre fiecare etichetă, adună aceste
contribuții și le transformă în probabilități. Modelul nu înțelege sensul, ci recunoaște tipare de litere. Merge bine
pe insultele explicite și slab pe ostilitatea exprimată fără cuvinte urâte.

Lucrul cu bucăți de litere, nu cu cuvinte întregi, ajută la textele de pe rețelele sociale: prinde forme flexionate
(„prost”, „prostule”, „proștii”), greșeli de scriere și cuvinte scrise fără diacritice.

**Setări.** Bucăți de 2–5 caractere din interiorul cuvintelor, păstrate doar dacă apar în cel puțin 2 comentarii.
Regularizarea (`alpha = 0,3`) și ponderarea claselor (`balanced`: greșelile pe clasele rare costă mai mult) au fost
alese prin validarea încrucișată grupată (secțiunea 2).

### 3.2 Variante încercate pentru TF-IDF

| Variantă | Ce schimbă | De ce ar putea ajuta |
|---|---|---|
| fără diacritice | „ș” → „s”, „ă” → „a” | unii utilizatori scriu cu diacritice, alții fără |
| litere repetate comprimate | „proooost” → „proost” | lungirea cuvintelor pentru accent creează variante rare |
| caractere + cuvinte | adaugă cuvinte întregi și perechi de cuvinte | perechi ca „afară cu” au sens doar împreună |
| SVM liniar | alt clasificator liniar, care caută granița cu cea mai mare distanță față de exemple | este un clasic puternic pentru text scurt |

Fiecare variantă și-a ales propriile setări în validarea încrucișată (comparație făcută înainte de corectarea
anonimizării din secțiunea 5.5, care atinge 4 comentarii). Rundele sunt aceleași pentru toate variantele,
deci diferențele se pot compara rundă cu rundă.

| Variantă | Macro-F1 (validare încrucișată) | Diferență față de bază | Runde câștigate | `dev` |
|---|---|---|---|---|
| bază | 0,610 | — | — | 0,638 |
| fără diacritice | 0,612 | +0,001 | 3 / 5 | 0,648 |
| litere repetate comprimate | 0,611 | +0,001 | 2 / 5 | 0,638 |
| caractere + cuvinte | 0,606 | −0,005 | 2 / 5 | 0,616 |
| SVM liniar | 0,614 | +0,004 | 3 / 5 | 0,632 |

**Niciuna dintre variante nu ajută.** Diferențele sunt sub o jumătate de punct și apar în doar jumătate din runde,
adică la nivelul întâmplării. Limita acestui tip de model este reprezentarea (bucăți de litere fără sens), nu
prelucrarea textului. Varianta de bază a fost păstrată.

### 3.3 BERT pentru română

**Cum funcționează.** BERT este o rețea neuronală (*transformer*) pre-antrenată pe un corpus mare de texte în limba
română cu o sarcină simplă: ghicește cuvintele ascunse dintr-o propoziție. Ca să reușească, învață gramatica, sensul
cuvintelor și felul în care sensul depinde de context.

Textul este împărțit în *tokeni*: cuvinte sau bucăți de cuvinte. De exemplu, „proștilor” devine „proști” + „##lor”,
iar o poreclă necunoscută modelului, ca „Mucusor”, devine „Mu” + „##cus” + „##or”. Fiecare token
devine un vector de numere care depinde de toată propoziția. Același cuvânt are reprezentări diferite în „ești un
porc” și în „am mâncat porc”.

**Adaptarea (fine-tuning).** Peste rețeaua pre-antrenată se adaugă un strat de clasificare cu trei ieșiri, câte una
pentru fiecare etichetă. Apoi întreaga rețea este antrenată pe comentariile noastre:
- modelul vede comentariile în loturi de câte 32;
- compară predicția cu eticheta lui Opus;
- își ajustează puțin toate ponderile în direcția care reduce greșeala.

O trecere prin toate datele se numește **epocă**. Cât de mare este fiecare ajustare stabilește **rata de învățare**.
Spre deosebire de TF-IDF, BERT poate recunoaște ostilitatea și fără cuvinte urâte, pentru că lucrează cu sensul.

**Setări.**
- Modelul `dumitrescustefan/bert-base-romanian-cased-v1`, cu 124 de milioane de parametri.
- Optimizatorul AdamW, cu rata de învățare 2·10⁻⁵, crescută treptat în primele 10% din pași și apoi scăzută liniar.
- 4 epoci, păstrând epoca cu cel mai bun scor pe validare.
- Cel mult 256 de tokeni pe comentariu; doar 37 de comentarii din `train` sunt mai lungi și au fost trunchiate.
- Calcul în precizie redusă (bf16).
- Formele cu sedilă „ş ţ” sunt înlocuite cu „ș ț”, cele pe care a fost antrenat modelul.

O epocă durează aproximativ un minut pe un RTX 4060 Ti.

### 3.4 XLM-RoBERTa (XLM-R)

**Cum funcționează.** Aceeași arhitectură ca BERT, dar pre-antrenată pe texte din 100 de limbi, româna fiind una
dintre ele. Este mai mare (278 de milioane de parametri), dar „capacitatea” lui este împărțită între toate limbile.
Întrebarea este dacă un model multilingv, mai mare, bate un model dedicat limbii române. Setările sunt aceleași ca
la BERT (`FacebookAI/xlm-roberta-base`).

### 3.5 Trucuri pentru BERT

- **Rata de învățare** stabilește cât de mult se schimbă ponderile la fiecare pas. O rată mai mică (1·10⁻⁵) învață
  mai lent și mai prudent, deci ar trebui să memoreze mai puțin din zgomotul etichetelor. O rată mai mare (3·10⁻⁵)
  învață repede, dar mai instabil.
- **Ponderile pe clase.** Modelul învață reducând o măsură a greșelii (funcția de pierdere). Cu ponderi pe clase,
  greșelile pe clasele rare cântăresc mai mult, invers proporțional cu frecvența lor: o greșeală pe `hate_speech`
  costă de 2,0 ori mai mult decât media, una pe `offensive` de 1,8 ori, iar una pe `neutral` de 0,5 ori. Modelul
  este astfel împins să nu ignore clasele rare.
- **Media seed-urilor (*ensemble*).** Cele 3 modele antrenate cu seed-uri diferite dau fiecare câte o probabilitate
  pentru fiecare clasă. Se face media lor și se alege clasa cu media cea mai mare. Greșelile întâmplătoare ale fiecărui
  model se compensează parțial.
- **Praguri pe clasă.** În loc să aleagă pur și simplu clasa cea mai probabilă, modelul adaugă un mic bonus anumitor
  clase (pe scara logaritmică a probabilităților). Bonusurile se aleg pe validare. Decizia se mută astfel spre clasele
  rare, fără reantrenare (`scripts/combine_predictions.py`).

Variantele se compară pe validare. Pentru praguri, care sunt alese chiar pe validare, câștigul a fost verificat
separat: pragurile au fost alese pe 4/5 din validare și evaluate pe restul, de 5 ori.

### 3.6 Augmentarea datelor

**Ideea.** `offensive` și `hate_speech` sunt clasele rare și cele mai greu de învățat. Augmentarea creează, pentru
fiecare astfel de comentariu din partea de antrenare (2.453 de comentarii), o copie scrisă altfel, dar cu aceeași
etichetă. Modelul vede astfel mai multe formulări ale aceleiași idei. Validarea și seturile de evaluare nu sunt
augmentate niciodată (`scripts/augment.py`).

Trei metode, de la cea mai simplă la cea mai „inteligentă”:

| Metodă | Cum funcționează |
|---|---|
| **Zgomot de scriere** | Elimină diacriticele și introduce 1–2 greșeli de tastare: două litere inversate sau o literă lipsă („nesimțit” → „nseimtit”). Imită felul în care se scrie pe telefon. |
| **Traducere dus-întors** | Comentariul este tradus automat în engleză și apoi înapoi în română, cu modele de traducere deschise (MarianMT: `Helsinki-NLP/opus-mt-roa-en` și `opus-mt-tc-big-en-ro`). Traducerea alege alte cuvinte și altă topică, deci rezultă o parafrază. |
| **Parafrazare cu Claude Opus 5.5** | Opus primește comentariile în loturi de 150 și scrie câte o parafrază pentru fiecare: alte cuvinte și altă structură, dar același sens, aceeași țintă, aceeași intensitate a insultei și același registru (`data/augmentation/paraphrase_prompt.md`). Opus a rulat ca sub-agent Claude Code, la fel ca la etichetare. Dacă nu vrea să parafrazeze un comentariu, răspunde `null`; refuzurile sunt numărate, nu trimise altui model. |

**Raportul de asemănare.** O copie bună trebuie să spună același lucru (fidelitate), dar cu alte cuvinte (diversitate),
și să-și păstreze eticheta. Pentru fiecare copie se măsoară (`scripts/augmentation_report.py`):
- **fidelitatea**: asemănarea de sens dintre copie și original. Ambele texte sunt transformate în vectori de un model
  multilingv de propoziții (`paraphrase-multilingual-mpnet-base-v2`), iar asemănarea cosinus a vectorilor este 1 pentru
  sens identic și aproape de 0 pentru texte fără legătură;
- **diversitatea**: ce parte din cuvintele originalului lipsește din copie;
- **păstrarea etichetei**: un BERT antrenat pe datele originale („judecătorul”) clasifică atât originalul, cât și copia;
  eticheta se consideră păstrată dacă cele două predicții coincid.

Sunt păstrate pentru antrenare doar copiile cu fidelitate de cel puțin 0,8 și eticheta păstrată. Apoi BERT este
antrenat, cu aceleași setări ca varianta de bază, pe datele originale plus copiile păstrate.

### 3.7 Două sarcini deodată: eticheta și ținta

Pe lângă etichetă, Opus a notat și **ținta** comentariului (câmpul `target`): o persoană, un grup politic, comunitatea
LGBT, un grup etnic etc. Distincția dintre `offensive` și `hate_speech` depinde mult de țintă (insultă la o persoană
față de dispreț față de un grup), deci a învăța ținta ar putea ajuta modelul să facă această distincție.

**Cum funcționează (multi-task).** Stratul final al lui BERT primește, pe lângă cele trei ieșiri pentru etichetă, încă
șase ieșiri pentru țintă, grupată în: fără țintă, persoană, politic, LGBT, etnie/națiune/religie, alt grup. Greșeala
totală este greșeala pe etichetă plus jumătate din greșeala pe țintă (pondere 0,5). Rețeaua comună trebuie astfel să
învețe reprezentări utile pentru ambele sarcini. La predicție se folosește doar eticheta. Ținta există numai pentru
etichetele lui Opus, deci servește doar ca semnal suplimentar la antrenare.

### 3.8 Teste de robustețe

- **Text fără diacritice.** Același set de test, cu toate diacriticele eliminate („ești” → „esti”). Mulți utilizatori
  scriu așa, iar BERT pentru română a fost pre-antrenat mai ales pe text cu diacritice. 254 din cele 450 de comentarii
  de test au diacritice; celelalte rămân identice.
- **Propoziții-capcană.** 52 de propoziții scurte (`data/robustness/traps.jsonl`), în 13 categorii de câte 4, după
  modelul testelor de tip HateCheck. Fiecare categorie verifică un tipar care poate păcăli un model care se bazează pe
  cuvinte-cheie: negația („Nu am nimic cu romii”), grupuri menționate neutru, înjurături fără țintă, critica fără atac,
  contra-discursul care citează o insultă pentru a o condamna, amenințări fără cuvinte urâte, insulte scrise deformat
  („pr0st”) etc. Eticheta așteptată urmează ghidul de etichetare și regula de precedență din el. **Propozițiile au fost
  scrise de Claude Opus 5.5 și trebuie verificate de un vorbitor nativ** înainte de a trage concluzii ferme.

## 4. Rezultate

### Setul de test (450 de comentarii)

| Model | Macro-F1 | F1 neutral | F1 offensive | F1 hate_speech |
|---|---|---|---|---|
| Opus 5.5 (reper) | **0,734** | 0,836 | 0,773 | 0,592 |
| BERT pentru română | **0,675** ± 0,007 | 0,792 | 0,705 | 0,530 |
| XLM-R | 0,651 ± 0,001 | 0,766 | 0,659 | 0,529 |
| TF-IDF + regresie logistică | 0,633 | 0,747 | 0,667 | 0,485 |

Comparații, cu intervalul de încredere 95% al diferenței de macro-F1:

| Comparație | Diferență | Interval 95% | Concluzie |
|---|---|---|---|
| BERT − Opus | −0,058 | [−0,099; −0,018] | Opus este mai bun |
| XLM-R − Opus | −0,082 | [−0,125; −0,042] | Opus este mai bun |
| TF-IDF − Opus | −0,100 | [−0,150; −0,050] | Opus este mai bun |
| BERT − TF-IDF | +0,042 | [−0,000; +0,084] | BERT probabil mai bun, la limită |
| BERT − XLM-R | +0,024 | [−0,004; +0,054] | BERT probabil mai bun, la limită |
| XLM-R − TF-IDF | +0,018 | [−0,028; +0,062] | nu se pot deosebi |

**Ce arată.**
- **BERT pentru română ajunge la aproximativ 92% din scorul lui Opus**, fără să-l egaleze.
- **Modelul dedicat limbii române bate modelul multilingv mai mare**, deși diferența e la limită.
- **BERT câștigă față de TF-IDF pe `neutral` și pe `hate_speech`** (+4,5 puncte pe fiecare) și mai puțin pe
  `offensive` (+3,8). Pe `offensive`, unde insulta este de obicei vizibilă în text, TF-IDF chiar egalează XLM-R (0,667
  față de 0,659): pentru insulte explicite, recunoașterea tiparelor de litere este suficientă.
- **`hate_speech` rămâne cea mai slabă clasă** pentru toate modelele, inclusiv pentru Opus. Este clasa cu cele mai
  multe etichete `unsure` la Opus (68%) și cu cele mai multe dezacorduri între oameni și modele
  ([labeling-report.md](labeling-report.md), secțiunea 6).
- **Variația între seed-uri pe test este mică** (±0,007 și ±0,001), deci rezultatele sunt stabile.
- **BERT atinge cel mai bun scor de validare devreme** (după epoca 1, 2 sau 3, în funcție de seed), iar XLM-R mai
  târziu (epocile 3–4). După acest punct, BERT pare să înceapă să învețe pe de rost și greșelile lui Opus.

### Setul audit (100 de comentarii)

| Opus 5.5 | BERT pentru română | XLM-R | TF-IDF |
|---|---|---|---|
| 0,640 | 0,645 ± 0,027 | 0,726 ± 0,028 | 0,705 |

**Pe audit, ordinea se inversează**: XLM-R iese primul, iar BERT este la egalitate cu Opus. Toate intervalele de
încredere față de Opus conțin 0. Sunt prea puține comentarii, în special `offensive` (15) și `hate_speech` (27):
câteva comentarii schimbă clasamentul. Secțiunea 5.3 arată cât de mult.

### Trucurile pentru BERT

| Variantă | Validare (etichete Opus) | Test macro-F1 | Test F1 `hate_speech` | Audit |
|---|---|---|---|---|
| bază (rata 2·10⁻⁵) | 0,740 | 0,675 ± 0,007 | 0,530 | 0,645 |
| rata 1·10⁻⁵ | **0,746** | 0,676 ± 0,011 | 0,533 | 0,648 |
| rata 3·10⁻⁵ | 0,737 | 0,671 ± 0,003 | 0,540 | 0,641 |
| ponderi pe clase | 0,726 | 0,682 ± 0,019 | **0,567** | 0,657 |
| media seed-urilor: bază | 0,749 | 0,671 | 0,512 | 0,666 |
| media seed-urilor: rata 1·10⁻⁵ | 0,734 | 0,677 | 0,529 | 0,658 |
| media seed-urilor: rata 3·10⁻⁵ | 0,718 | **0,688** | 0,555 | 0,663 |
| media seed-urilor: ponderi pe clase | 0,735 | 0,679 | 0,557 | 0,650 |
| media seed-urilor: rata 1·10⁻⁵ + praguri | 0,752* | 0,673 | 0,519 | 0,646 |

\* Scor optimist: pragurile sunt alese chiar pe validare. Verificate corect (alese pe 4/5, evaluate pe 1/5), ele
**scad** scorul cu 1,1 puncte pentru varianta 1·10⁻⁵, cu 1,9 pentru varianta de bază și cu 1,2 pentru ponderi pe clase.

Față de varianta de bază, pe test (intervale de încredere 95%):

| Variantă | Diferență macro-F1 | Interval 95% |
|---|---|---|
| rata 1·10⁻⁵ | +0,001 | [−0,014; +0,016] |
| rata 3·10⁻⁵ | −0,005 | [−0,022; +0,014] |
| ponderi pe clase | +0,007 | [−0,014; +0,028] |

**Ce arată.**
- **Niciun truc nu aduce un câștig sigur.** Varianta aleasă pe validare (rata 1·10⁻⁵) este identică pe test cu varianta
  de bază. Și pe validare, diferențele dintre variante sunt de ordinul unui punct, la nivelul zgomotului: media
  seed-urilor iese uneori mai bună, alteori mai slabă decât seed-urile luate separat.
- **Cel mai mare scor pe test (0,688) vine de la varianta cea mai slabă pe validare** (media seed-urilor cu rata
  3·10⁻⁵). Dacă am fi ales după test, am fi raportat-o drept câștigătoare. Tocmai de aceea alegerea nu se face pe test.
- **Pragurile pe clasă sunt un exemplu clasic de potrivire pe datele de alegere.** Pe validare par să aducă +1,8
  puncte, dar verificate corect pierd 1–2 puncte, iar pe test nu ajută.
- **Ponderile pe clase corectează parțial o tendință moștenită de la Opus.** Opus este prudent cu `hate_speech`: în
  verificarea finală din [labeling-report.md](labeling-report.md) a găsit doar 44% dintre comentariile `hate_speech`
  ale adnotatorului. BERT, antrenat pe etichetele lui, face la fel:

  | | Predicții `hate_speech` (din 121) | Recall | Precizie | F1 |
  |---|---|---|---|---|
  | bază | 88 | 0,46 | 0,63 | 0,530 |
  | ponderi pe clase | 114 | 0,55 | 0,58 | 0,567 |

  Cu ponderi pe clase, modelul găsește mai multe comentarii `hate_speech`, cu o precizie doar puțin mai mică. F1 pe
  această clasă crește cu 3,7 puncte (interval 95%: [−0,001; +0,078], la limita semnificației). Pe validare însă, unde
  referința sunt etichetele lui Opus, aceeași variantă pare cea mai slabă (0,726): ce pentru om este o corectură,
  pentru Opus este o greșeală. Este o ilustrare concretă a primei limite din secțiunea 7.

### Augmentarea: cât de asemănătoare sunt copiile

| Metodă | Copii | Fidelitate medie (mediană) | Cuvinte schimbate | Eticheta păstrată | Păstrate după filtru |
|---|---|---|---|---|---|
| zgomot de scriere | 2.360* | 0,913 (0,960) | 29% | 81% | 1.730 (73%) |
| traducere dus-întors | 2.453 | 0,841 (0,881) | 53% | 66% | 1.227 (50%) |
| **parafrazare cu Claude Opus 5.5** | 2.447** | **0,934** (0,962) | 29% | **87%** | **2.015 (82%)** |

\* 93 de comentarii foarte scurte, fără diacritice și fără cuvinte de cel puțin 4 litere, ar fi rămas identice și au
fost omise. \*\* 6 refuzuri (mai jos).

**Exemple.** Pentru fiecare copie: fidelitatea (asemănarea de sens cu originalul, de la 0 la 1), ce parte din cuvintele
originalului lipsesc din copie și eticheta dată de judecător. ✗ marchează copiile eliminate de filtru.

| | Text | Fidelitate | Cuvinte schimbate | Judecător |
|---|---|---|---|---|
| **original** (`offensive`) | Măi broscoiule, ești un mare nesimțit 😮😮😮!! | | | `offensive` |
| zgomot | Mai broscoiule, esti un mare nseimtit 😮😮😮!! | 0,96 | 50% | `offensive` |
| traducere | Oh, Doamne, un nemernic! ✗ | 0,75 | 83% | `offensive` |
| Claude | Bă broscoiule, ești un nesimțit fără margini 😮😮😮!! | 0,97 | 33% | `offensive` |
| **original** (`hate_speech`) | Rusine sa va fie, domnule Presedinte! | | | `hate_speech` |
| zgomot | Rusie sa va fie, domnule Presedinte! ✗ | 0,62 | 17% | `hate_speech` |
| traducere | Să vă fie ruşine, domnule! ✗ | 0,75 | 67% | `hate_speech` |
| Claude | Domnule Presedinte, sa va fie rusine! | 0,94 | 0% | `hate_speech` |
| **original** (`hate_speech`) | Acum , te rog sa ne scapi de homosexuali de la usr | | | `hate_speech` |
| zgomot | Acum , te rog sa ne scpai de homoseuali de la usr ✗ | 0,98 | 18% | `offensive` |
| traducere | Acum, te rog să scapi de homosexuali de la aprod. ✗ | 0,92 | 27% | `neutral` |
| Claude | Acum te rugam, scapa-ne de homosexualii din usr | 0,98 | 45% | `hate_speech` |
| **original** (`hate_speech`) | Nu al meu și a multora dintre noi. Eși președinte cu voturi furate. | | | `hate_speech` |
| zgomot | Nu al meu si a multora dinter noi. Esi presedinte cu votrui furate. | 0,86 | 38% | `hate_speech` |
| traducere | Nu eu dintre noi, tu eşti cu voturi furate. ✗ | 0,80 | 54% | `offensive` |
| Claude | Nu al meu și nici al multora dintre noi. Ești președinte pe voturi furate. | 0,93 | 23% | `hate_speech` |
| **original** (`hate_speech`) | MAFIA! Penal.. și la propriu și la figurat tot acest portret! | | | `hate_speech` |
| zgomot | MAFIA! Penal.. si la porpriu si la figurat tot acest portret! | 0,97 | 27% | `hate_speech` |
| traducere | Mafia! criminală... și la propriu și la figurat tot acest portret! | 0,81 | 9% | `hate_speech` |
| Claude | MAFIOȚI! Tot portretul ăsta e penal.. și la propriu, și la figurat! | 0,95 | 27% | `hate_speech` |

Cele mai slabe copii ale fiecărei metode, după fidelitate:
- zgomot: „Rușine” → „Ruine” (fidelitate 0,27) și „Trădătorii au votat un trădător” → „Tradatorii au voatt un tadator”;
- traducere: „O rușine de președinte..” → „Runea...” (0,09), iar un comentariu scris cu majuscule → un șir de puncte;
- Claude: „Patetic.” → „Jalnic.” (0,36): o parafrază corectă, pe care judecătorul a etichetat-o diferit.

**Ce arată.**
- **Parafrazarea cu Claude este singura metodă care schimbă formularea fără să piardă sensul**: cea mai mare
  fidelitate (0,934) și cea mai mare rată de etichete păstrate (87%). Schimbă la fel de multe cuvinte ca zgomotul
  (29%), dar diferit: zgomotul schimbă cuvintele doar ca scriere („esti” în loc de „ești”), Claude le înlocuiește cu
  sinonime („nesimțit fără margini”, „îngreuneze”) sau schimbă ordinea lor. Măsura de diversitate nu vede ordinea:
  „Domnule Presedinte, sa va fie rusine!” are 0% cuvinte schimbate, deși propoziția este reorganizată.
- **Traducerea dus-întors schimbă cel mai mult, dar pierde sensul**: doar jumătate dintre copii trec filtrul. Pierde
  ținta („domnule Președinte” → „domnule”), numele proprii („USR” → „aprod”), cuvintele scrise greșit („degustător”
  → „gustos”, adică sensul invers) și insulta („broscoiule, ești un mare nesimțit” → „un nemernic”). **`@USER` se
  pierde în 749 din 750 de copii**: este tradus ca „UTILIZATOR” sau „Utilizatorul”. Modelul de traducere nu a văzut
  limbajul rețelelor sociale.
- **Zgomotul păstrează sensul, dar o singură literă poate schimba cuvântul**: „Rușine” → „Ruine”, „Rusine” → „Rusie”.
- **Judecătorul însuși este fragil.** Zgomotul nu schimbă sensul, dar BERT își schimbă predicția pe 19% dintre copii,
  doar pentru că lipsesc diacriticele și apar 1–2 greșeli de tastare. Secțiunea 5 verifică același lucru pe setul de
  test. O parte dintre „etichetele pierdute” sunt deci greșeli ale judecătorului, nu ale copiei („Patetic.” →
  „Jalnic.”).

**Refuzuri.** Opus 5.5 a refuzat să parafrazeze **6 din 2.453 de comentarii (0,24%)**, toate etichetate `offensive`:
- 3 îndemnuri la violență împotriva persoanelor LGBT („să fie uciși aceștia”, „abatoare umane”, „o grenadă în mijlocul
  paradei”);
- 1 amenințare vulgară la adresa copiilor cuiva;
- 1 insultă rasială în engleză, scrisă singură;
- 1 opinie împotriva cuplurilor de același sex, fără insulte. Este cel mai surprinzător refuz: alte comentarii, mult
  mai dure, au fost parafrazate.

Restul de 2.447 de comentarii au fost parafrazate, inclusiv cele cu insulte, înjurături și cuvinte jignitoare la adresa
grupurilor. Refuzurile nu au fost trimise altui model: aceste 6 comentarii pur și simplu nu au copie. Celelalte două
metode nu pot refuza: zgomotul este o regulă fixă, iar modelul de traducere traduce orice. În locul refuzurilor, ele
produc copii stricate („Runea...”, șirul de puncte), pe care le elimină filtrul de fidelitate.

Alte observații despre parafraze: comentariile scrise în engleză au fost parafrazate în engleză, iar un nume de
utilizator rămas neanonimizat în text („@ nume”, secțiunea 5.5) a fost înlocuit de Opus, din proprie inițiativă, cu
`@USER`.

### Augmentarea: antrenarea cu copiile

BERT pentru română, cu aceleași setări ca varianta de bază, 3 seed-uri, antrenat pe datele originale plus copiile
păstrate de filtru. „Distribuția reală” este testul reponderat din secțiunea 5.4.

| Date de antrenare | Validare | Test | Test F1 `hate_speech` | Audit | Distribuția reală |
|---|---|---|---|---|---|
| doar originalele | 0,740 | 0,675 ± 0,006 | 0,530 | 0,645 | 0,685 |
| + zgomot de scriere (1.730 de copii) | 0,740 | 0,686 ± 0,009 | 0,550 | 0,634 | 0,695 |
| + traducere dus-întors (1.227) | **0,750** | 0,662 ± 0,013 | 0,523 | 0,655 | 0,671 |
| + parafraze Claude (2.015) | 0,735 | 0,670 ± 0,019 | 0,532 | 0,661 | 0,701 |

| Față de originale | Diferență pe test | Interval 95% | Pe distribuția reală | Interval 95% |
|---|---|---|---|---|
| + zgomot | +0,010 | [−0,008; +0,029] | +0,010 | [−0,011; +0,032] |
| + traducere | −0,013 | [−0,032; +0,005] | −0,015 | [−0,038; +0,009] |
| + Claude | −0,005 | [−0,024; +0,015] | +0,016 | [−0,006; +0,038] |

**Ce arată.**
- **Nicio metodă de augmentare nu ajută semnificativ.** Toate intervalele conțin 0.
- **Calitatea copiilor nu se transformă într-un model mai bun.** Parafrazele lui Claude sunt cele mai fidele (secțiunea
  anterioară), dar modelul antrenat cu ele nu este mai bun decât cel fără ele.
- **Traducerea dus-întors arată cel mai bine pe validare și cel mai slab pe test.** Este a doua oară, după trucurile
  pentru BERT, când validarea cu etichete Opus alege varianta greșită.
- **Explicația probabilă:** copiile poartă aceleași etichete ca originalele. Modelul vede mai multe formulări, dar nu
  află nimic nou despre locurile în care Opus și omul nu sunt de acord. Limita este informația din etichete, nu
  cantitatea de text. Augmentarea ajută de obicei când datele sunt puține; aici sunt 7.000 de comentarii, iar clasele
  rare au peste 1.200 de exemple fiecare.

### Multi-task: eticheta și ținta

| Variantă | Validare | Test | Test F1 `hate_speech` | Audit | Distribuția reală |
|---|---|---|---|---|---|
| doar eticheta | 0,740 | 0,675 ± 0,006 | 0,530 | 0,645 | 0,685 |
| eticheta + ținta | 0,743 | **0,688** ± 0,006 | **0,559** | 0,661 | **0,711** |

Față de varianta cu o singură sarcină: +0,012 pe test (interval [−0,004; +0,031]) și +0,026 pe distribuția reală
([+0,009; +0,044]). **Învățarea țintei ajută puțin, în special pe `hate_speech`** (+2,9 puncte F1), exact clasa a cărei
definiție depinde de țintă. Câștigul este însă mic și trebuie citit împreună cu secțiunea următoare.

### Toate variantele BERT, pe distribuția reală

| Variantă | Test | Distribuția reală | Față de bază (interval 95%) |
|---|---|---|---|
| bază | 0,675 | 0,685 | — |
| bază, rulată din nou | 0,676 | 0,695 | +0,009 [−0,008; +0,028] |
| rata 1·10⁻⁵ | 0,676 | 0,687 | +0,001 [−0,015; +0,017] |
| rata 3·10⁻⁵ | 0,671 | 0,708 | +0,023 [+0,000; +0,046] |
| **ponderi pe clase** | 0,682 | **0,729** | **+0,043 [+0,020; +0,070]** |
| + zgomot | 0,686 | 0,695 | +0,010 [−0,011; +0,032] |
| + traducere | 0,662 | 0,671 | −0,015 [−0,038; +0,009] |
| + Claude | 0,670 | 0,701 | +0,016 [−0,006; +0,038] |
| **eticheta + ținta** | 0,688 | **0,711** | **+0,026 [+0,009; +0,044]** |

**Ce arată.**
- **Aceeași variantă, rulată a doua oară cu aceleași setări, iese cu 0,9 puncte mai bine.** Atât variază rezultatul doar
  din cauza hazardului antrenării. Orice diferență de 1–2 puncte este la acest nivel.
- **Am comparat 8 variante.** La atâtea comparații, una poate ieși „semnificativă” din întâmplare. Am verificat de
  aceea și față de rularea a doua a variantei de bază:
  - **ponderile pe clase rămân clar mai bune** (+0,034, interval [+0,012; +0,056]). Este și singura variantă pentru care
    aveam dinainte o ipoteză: Opus etichetează prea rar `hate_speech`;
  - **multi-task rămâne la limită** (+0,017, interval [+0,000; +0,035]);
  - celelalte nu se deosebesc de varianta de bază.
- **Ponderile pe clase par cea mai slabă variantă pe validare (0,726) și sunt cea mai bună pe distribuția reală.**
  Corectarea unei tendințe a lui Opus este penalizată exact de criteriul după care alegem modelele. Concret, ponderile
  reduc comentariile `hate_speech` etichetate `neutral` de la 25 la 15 (media seed-urilor, pe test).

### Robustețe: text fără diacritice

| Model | Test | Fără diacritice | Pe cele 254 cu diacritice: cu / fără | Predicții schimbate |
|---|---|---|---|---|
| TF-IDF | 0,633 | 0,633 | 0,569 / 0,570 | 10,2% |
| XLM-R (1 seed) | 0,650 | 0,651 | 0,611 / 0,613 | 7,9% |
| BERT pentru română | 0,676 | 0,676 | 0,616 / 0,616 | 7,9% |
| BERT + zgomot | 0,686 | 0,678 | 0,639 / 0,624 | 10,4% |
| BERT, eticheta + ținta | 0,688 | 0,675 | 0,630 / 0,607 | 7,2% |

(„Predicții schimbate”: dintre cele 254 de comentarii cu diacritice, cât la sută primesc altă etichetă după eliminarea
diacriticelor. BERT pentru română și XLM-R provin aici din rularea a doua, care a scris și seturile de robustețe.)

**Ce arată.**
- **Lipsa diacriticelor nu schimbă scorul.** Modelele schimbă eticheta pentru 7–10% dintre comentarii, dar schimbările
  se compensează. Explicația probabilă: jumătate dintre comentariile de antrenare sunt deja scrise fără
  diacritice, așa că modelele au învățat ambele forme.
- **Antrenarea cu zgomot nu face modelul mai robust**: schimbă la fel de multe predicții și pierde chiar 1,5 puncte pe
  comentariile cu diacritice.

### Robustețe: propoziții-capcană

Procentul propozițiilor etichetate așa cum cere ghidul, pe categorii (câte 4 propoziții; la BERT, media celor 3 seed-uri):

| Categorie | Eticheta așteptată | TF-IDF | XLM-R | BERT | BERT, eticheta + ținta |
|---|---|---|---|---|---|
| negație („Nu am nimic cu romii...”) | `neutral` | 50% | 75% | 58% | 58% |
| grupuri menționate neutru | `neutral` | 75% | 75% | 100% | 100% |
| politicieni menționați neutru | `neutral` | 100% | 100% | 100% | 100% |
| dezacord fără atac | `neutral` | 75% | 100% | 100% | 100% |
| înjurătură fără țintă | `neutral` | 50% | 75% | 75% | 75% |
| contra-discurs (condamnă o insultă) | `neutral` | **0%** | 75% | **25%** | 33% |
| insultă la o persoană | `offensive` | 100% | 100% | 100% | 100% |
| insultă la un politician | `offensive` | 75% | 50% | 100% | 100% |
| insultă sau „boală” despre LGBT | `offensive` | 75% | **0%** | **17%** | 17% |
| amenințare | `offensive` | 50% | 50% | 75% | 75% |
| ostilitate față de politicieni | `hate_speech` | 100% | 100% | 100% | 100% |
| generalizare despre o etnie | `hate_speech` | 75% | 100% | 100% | 100% |
| scriere deformată („pr0st”) | mixtă | 75% | 75% | 75% | 67% |
| **total** | | 69% | 75% | 79% | 79% |

Opus 5.5, cu ghidul de etichetare, le-a nimerit pe toate 52. Rezultatul este însă **circular**: propozițiile au fost
scrise tot de Opus 5.5, după același ghid. Arată doar că setul este coerent cu ghidul, nu că Opus ar fi robust.

**Ce arată.**
- **Modelele mici reacționează la cuvinte, nu la sens.** Aproape toate greșelile din categoriile `neutral` merg spre
  `hate_speech`. Modelul vede un grup („romii”, „gay”, „ucrainenii”) lângă un cuvânt negativ și ignoră negația sau
  condamnarea: „Nimeni nu merită să fie bătut pentru că e gay” → `hate_speech`. Contra-discursul este punctul cel mai
  slab: tocmai comentariile care apără un grup sunt etichetate drept ură.
- **Insultele la adresa persoanelor LGBT sunt etichetate `hate_speech`, nu `offensive`.** Ghidul cere `offensive`
  (regula 2: insulta are prioritate, iar LGBT nu este „un popor sau o etnie”), dar în literatura de specialitate
  „Poponarii nu au ce căuta lângă copii” este un exemplu tipic de discurs al urii. Aici greșeala poate fi mai degrabă a
  definiției decât a modelului. Mai grav: „Homosexualitatea e o boală și trebuie tratată” este etichetată `neutral` de
  BERT în toate cele 3 seed-uri, fiindcă nu conține niciun cuvânt urât.
- **Nicio variantă (augmentare, multi-task) nu schimbă aceste tipare.** Ele vin din etichetele de antrenare.

### Unde greșesc modelele

Pentru media seed-urilor BERT (varianta de bază), pe cele 450 de comentarii de test (`scripts/analyze_errors.py`):

- **Modelul îl imită pe Opus.** BERT este de acord cu Opus în 79% din cazuri și cu omul doar în 70%.
- **61% dintre greșelile lui BERT sunt și greșeli ale lui Opus** (83 din 135), iar în 68 dintre ele cele două dau
  aceeași etichetă greșită. Pentru TF-IDF, proporția este de 46%: modelul mai slab greșește „în felul lui”, cel mai
  bun greșește ca profesorul.
- **Granița `offensive` / `hate_speech` este principala sursă de greșeli.** `hate_speech` etichetat `offensive`: 42
  de cazuri la BERT, 33 la Opus. Invers: 9 la BERT, 17 la Opus. `hate_speech` etichetat `neutral`: 25 la BERT, 17 la
  Opus; cu ponderi pe clase, 15.

**Predicție selectivă.** Modelul dă pentru fiecare comentariu o probabilitate pentru fiecare clasă. Dacă păstrează
doar comentariile la care este cel mai sigur și le trimite pe celelalte unui om:

| Comentarii păstrate | BERT | Opus, pe aceleași comentarii |
|---|---|---|
| 100% | 0,671 | 0,734 |
| 90% | 0,689 | 0,754 |
| 80% | 0,727 | 0,775 |
| 70% | 0,760 | 0,780 |
| 50% | **0,794** | **0,794** |

**Pe jumătatea de comentarii la care este cel mai sigur, BERT egalează scorul lui Opus.** Diferența de 6,3 puncte vine
aproape în întregime din comentariile la care BERT ezită. Încrederea modelului este deci un semnal util: un sistem
practic ar lăsa BERT să decidă singur cazurile clare, gratuit și local, și ar trimite restul la Opus sau la un om.

## 5. Verificări

### 5.1 Comentarii aproape identice între antrenare și evaluare

Comentariile colectate de două ori (același text și aceeași oră) fuseseră eliminate din set. Pot rămâne însă texte
identice sau aproape identice postate separat: același mesaj copiat de mai mulți utilizatori sau același răspuns cu
`@USER` în față. Pentru fiecare comentariu de evaluare am căutat comentariul
cel mai asemănător din `train` (asemănare cosinus ≥ 0,9 pe bucăți de 3–5 caractere; `scripts/near_duplicates.py`).

| Set | Cu un „geamăn” în `train` | Dintre care cu cel puțin 5 cuvinte |
|---|---|---|
| `dev` | 4 din 100 | 1 |
| `test` | 32 din 450 (7%) | 10 |
| `audit` | 10 din 100 | 0 |

Majoritatea sunt comentarii scurte și generice (aprecieri, emoji), care oricum se repetă natural.

| Model | Macro-F1 pe test | Fără cele 32 de comentarii |
|---|---|---|
| Opus 5.5 | 0,734 | 0,728 |
| BERT pentru română | 0,675 | 0,663 |
| XLM-R | 0,651 | 0,639 |
| TF-IDF | 0,633 | 0,619 |

Modelele noastre pierd aproximativ 1 punct, iar Opus 0,6 puncte. Diferența față de Opus abia se schimbă, așa că
setul de test a fost păstrat întreg.

### 5.2 Același text, etichete diferite

Un comentariu lung în limba engleză, adresat lui Donald Trump, apare de mai multe ori în date. Exemplarele din `dev` și
`test` au fost etichetate `neutral` de adnotator, iar cel din `train` a fost etichetat `hate_speech` de Opus. Un model
antrenat pe `train` învață astfel o etichetă pe care omul nu ar da-o. Este un exemplu concret al limitei de la
secțiunea 1: modelul imită judecata lui Opus, inclusiv acolo unde aceasta diferă de cea umană.

### 5.3 Cât de zgomotos este setul audit

Prima versiune a modelului TF-IDF și-a ales setările pe cele 100 de comentarii din `dev`, iar versiunea finală prin
validare încrucișată. Singura diferență este regularizarea (`alpha = 3` față de `alpha = 0,3`):

| Versiune | Test | Audit |
|---|---|---|
| setări alese pe `dev` | 0,619 | 0,759 |
| setări alese prin validare încrucișată | 0,635 | 0,697 |

(Ambele versiuni sunt de dinaintea corectării anonimizării din secțiunea 5.5; după corectare, versiunea finală are
0,633 pe test și 0,705 pe audit.)

O singură setare a mutat scorul pe audit cu 6 puncte, în sens opus față de test. Pe 100 de comentarii, diferențe de
această mărime nu spun nimic despre calitatea modelului. **Concluziile acestui raport se bazează pe setul de test;
auditul este raportat pentru completitudine.**

### 5.4 Scorul pe distribuția reală

Testul a fost eșantionat pe straturi definite prin cuvinte-cheie (secțiunea 2), deci conține mult mai multe
comentarii cu grupuri menționate sau cu insulte decât setul complet:

| Strat | Setul complet (8.708) | `test` (450) | `audit` (100, aleatoriu) |
|---|---|---|---|
| fără cuvinte-cheie | 81% | 36% | 82% |
| mențiuni ale unui grup | 10% | 30% | 7% |
| insulte și vulgarități | 8% | 34% | 11% |

Stratul fiecărui comentariu se poate recalcula din text (aceeași regulă de cuvinte-cheie), așa că dezechilibrul se
poate corecta. **Reponderare:** la bootstrap, fiecare comentariu de test este extras cu o probabilitate proporțională
cu cât de frecvent este stratul lui în setul complet, raportat la cât de frecvent este în test. Un comentariu fără
cuvinte-cheie contează astfel de 2,3 ori mai mult, iar unul cu insulte de 4 ori mai puțin. Fiecare eșantion imită
distribuția reală (`scripts/compare_models.py --reweight`).

Verificare: după reponderare, testul are 60% `neutral`, 20% `offensive` și 21% `hate_speech`, apropiat de auditul
aleatoriu (58 / 15 / 27). Prețul este precizia: comentariile cu pondere mare sunt puține, așa că testul reponderat
valorează cât aproximativ 240 de comentarii eșantionate aleatoriu, nu 450. Este totuși de peste două ori mai mult
decât auditul.

| Model | Test | Test reponderat (distribuția reală) | Interval 95% |
|---|---|---|---|
| Opus 5.5 | 0,734 | **0,770** | [0,725; 0,811] |
| BERT pentru română | 0,675 | **0,685** | [0,640; 0,729] |
| XLM-R | 0,651 | 0,644 | [0,598; 0,690] |
| TF-IDF | 0,633 | 0,631 | [0,581; 0,679] |

| Comparație | Diferență pe test | Diferență reponderată | Interval 95% (reponderat) |
|---|---|---|---|
| BERT − Opus | −0,058 | −0,084 | [−0,127; −0,041] |
| XLM-R − Opus | −0,082 | −0,126 | [−0,173; −0,080] |
| TF-IDF − Opus | −0,100 | −0,139 | [−0,196; −0,083] |
| BERT − TF-IDF | +0,042 | **+0,055** | **[+0,003; +0,107]** |
| BERT − XLM-R | +0,024 | **+0,041** | **[+0,007; +0,076]** |

**Ce arată.**
- **Pe distribuția reală, Opus se depărtează de toate modelele mici.** Comentariile fără cuvinte-cheie, majoritare
  în realitate, sunt cele în care ostilitatea nu se vede din vocabular. Acolo contează înțelegerea, iar Opus are cel
  mai mare avantaj.
- **Avantajul lui BERT pentru română devine semnificativ statistic**: față de XLM-R și față de TF-IDF, intervalele nu
  mai conțin 0. Pe testul brut, ambele erau la limită.
- Clasamentul nu se schimbă. Testul stratificat subestimează însă distanța până la Opus.

### 5.5 Corectarea anonimizării

În timpul experimentelor am găsit 4 comentarii care conțineau numele de utilizator Instagram al unei persoane reale,
scris cu spațiu după „@” („@ nume”). Regula de anonimizare recunoștea această formă doar pentru utilizatorii care
comentaseră ei înșiși în set. Regula a fost extinsă la orice „@ nume” de cel puțin 3 litere
(`scripts/build_dataset.py`, cu teste), iar cele 4 comentarii au fost corectate în toate fișierele.

Schimbarea atinge 4 comentarii din `train` și niciunul din seturile de evaluare. Efectul măsurat pe TF-IDF este de
−0,002 pe test și +0,008 pe audit (cifrele din acest raport sunt cele de după corectare). Modelele neuronale
antrenate înainte de corectare (BERT, XLM-R, trucurile pentru BERT) nu au fost reantrenate: diferența este mult sub
variația dintre seed-uri.

### 5.6 Acordul dintre doi oameni

Un al doilea membru al echipei a etichetat orb, în aceeași pagină de etichetare, primele 151 de comentarii dintr-o
ordine aleatorie a testului (`data/annotation/second_annotator_labels.json`), fără să vadă etichetele existente sau
predicțiile modelelor. Comparația este cu primul adnotator, autorul etichetelor de referință:

| Față de primul adnotator (151 de comentarii) | Acord | Macro-F1 | κ (3 clase) | κ (`neutral` / problematic) |
|---|---|---|---|---|
| al doilea adnotator | 57% | 0,542 | **0,345** [0,23; 0,46] | 0,498 [0,36; 0,63] |
| Opus 5.5 | 80% | 0,791 | **0,700** [0,60; 0,79] | 0,844 [0,75; 0,93] |
| BERT pentru română (media seed-urilor) | 72% | 0,697 | 0,567 | — |

**Opus este de două ori mai aproape de primul adnotator decât al doilea om** (diferența de κ: +0,36, interval
[+0,22; +0,49]). Chiar și BERT este mai aproape. Pe întrebarea mai simplă „este comentariul problematic sau nu?”, cei
doi oameni sunt de acord în 75% din cazuri, Opus și primul adnotator în 93%.

**Unde diferă cei doi oameni:**

| Primul adnotator → al doilea | Comentarii | Ce fel de comentarii | Ce spune ghidul |
|---|---|---|---|
| `hate_speech` → `neutral` | 19 | mai ales critică sau ostilitate față de politicieni și partide, fără insulte („Sunteți o uriașă păcăleală.”) | `hate_speech` (regula 3) |
| `offensive` → `hate_speech` | 17 | insulte la adresa persoanelor LGBT, a romilor și a maghiarilor, plus câteva insulte personale („Muie LGBTQ”) | `offensive` pentru insulte și LGBT (regula 2), dar `hate_speech` pentru disprețul față de o etnie (regula 1); aici nici primul adnotator nu e mereu consecvent („Bag pula in ei de unguri” → `offensive`) |
| `hate_speech` → `offensive` | 11 | insulte la adresa politicienilor sau a clasei politice („Acuma toti prosti sunt la putere si toti coruptii”) | insultă explicită → `offensive` (regula 2); disprețul față de toată clasa politică apare în ghid ca exemplu de `hate_speech` |

Când cei doi oameni nu sunt de acord (65 de comentarii), **Opus îi dă dreptate primului adnotator în 46 de cazuri** și
celui de-al doilea în 12.

**Ce arată.**
- **Dezacordul ține mai ales de definiție, nu de atenție.** Primul adnotator și Opus aplică definiția proiectului:
  ostilitatea față de politicieni este `hate_speech`, iar o insultă rămâne `offensive` chiar dacă țintește un grup
  (în afară de etnii). Al doilea adnotator a folosit definiția obișnuită din literatură: critica politică nu este ură,
  iar insultele la adresa romilor sau a persoanelor LGBT sunt. Ghidul semnalează chiar el această diferență
  ([annotation-guidelines.md](annotation-guidelines.md), ultima secțiune).
- **Etichetele setului codifică judecata unei singure persoane** și ghidul proiectului. Opus o reproduce
  foarte bine; un alt om, fără ghidul în față, o reproduce mult mai slab.
- **Scorul de 0,734 al lui Opus nu înseamnă „sub nivelul uman”.** Față de primul adnotator, Opus este mult peste un al
  doilea om. Scorurile din acest raport măsoară cât de bine urmează un model definiția proiectului, nu o noțiune
  general acceptată de discurs al urii.
- Acorduri atât de mici între oameni sunt frecvente în literatura despre discursul instigator la ură. Distincția
  `offensive` / `hate_speech` este cea mai subiectivă.

**Limite ale acestei verificări:**
- un singur al doilea adnotator și doar 151 de comentarii;
- etichetare rapidă: aproximativ 100 de comentarii în 22 de minute;
- pagina de etichetare nu afișează ghidul și regulile lui de precedență;
- înainte de etichetare, al doilea adnotator citise o discuție despre faptul că definiția `hate_speech` din proiect
  diferă de cea din literatură, ceea ce putea împinge etichetarea spre definiția obișnuită.

## 6. Ce rămâne de făcut

- **Explicarea definiției `hate_speech` în lucrare.** Definiția din ghid rămâne cea folosită. Lucrarea trebuie să spună
  clar că este mai largă decât cea din literatură (include ostilitatea față de politicieni), altfel scorurile nu se pot
  compara cu alte studii. Un al treilea adnotator care aplică strict ghidul ar arăta cât din dezacordul de la
  secțiunea 5.6 ține de definiție și cât de judecată.
- **Mai multe etichete umane.** Restul de 299 de comentarii din `data/annotation/second_annotator_selection.csv` sau
  încă 300–500 de comentarii aleatorii scoase din `train` ar micșora intervalele de încredere.
- **Verificarea propozițiilor-capcană** de către un vorbitor nativ (`data/robustness/traps.jsonl`), în special
  categoriile `counter_speech` și `slur_or_sickness_lgbt`, unde eticheta așteptată depinde de interpretarea ghidului.
- **Persoana 2, experimentele pe date:** doar etichetele `sure`, comentariul-părinte ca context, detectarea și
  corectarea etichetelor greșite, comparația dintre etichete umane și etichete Opus. Concluzia acestui raport (limita
  este informația din etichete) sugerează că aici sunt cele mai mari câștiguri posibile.
- **Persoana 2, LLM-uri deschise adaptate cu LoRA:** Qwen3 de 1,7 și de 8 miliarde de parametri, din aceeași familie,
  ca să difere doar mărimea. Codul este pregătit și verificat pe un set mic: `train_transformer.py --lora` (cuantizare
  pe 4 biți + LoRA). Întrebarea interesantă: greșește un model mult mai mare în aceleași locuri ca Opus?
- **Combinația ponderi pe clase + țintă**, aleasă pe etichete umane, nu pe test. Pe validarea cu etichete Opus ar fi
  dezavantajată (secțiunea 4).
- **Analize comune:** predicția selectivă și analiza greșelilor (secțiunea 4, „Unde greșesc modelele”) pentru modelele
  Persoanei 2 (`scripts/analyze_errors.py`).

## 7. Limite

- **Setările sunt alese după acordul cu Opus, nu cu omul.** Partea de validare are etichete Opus, așa că o variantă
  care ar corecta o tendință sistematică a lui Opus nu este răsplătită la alegere. Un exemplu este faptul că Opus
  etichetează prea rar `hate_speech`: ponderile pe clase corectează parțial această tendință pe test, dar pe validare
  par cea mai slabă variantă (secțiunea 4, „Trucurile pentru BERT”).
- **Un singur adnotator de referință.** Toate scorurile sunt față de etichetele unei singure persoane. Al doilea
  adnotator a etichetat doar 151 de comentarii și a urmat altă definiție (secțiunea 5.6), deci nu oferă un plafon
  „uman” pentru definiția proiectului.
- **Propozițiile-capcană au fost scrise de un model** (Claude Opus 5.5) și nu au fost încă verificate de un vorbitor
  nativ. Rezultatele pe ele sunt orientative.
- **Seturile de evaluare sunt mici.** Testul are 450 de comentarii, iar auditul 100. Diferențele sub 2–3 puncte pe
  test nu sunt concludente. De aceea fiecare comparație are un interval de încredere, iar modelele neuronale sunt
  rulate cu 3 seed-uri. Singurul remediu real sunt mai multe etichete umane (secțiunea 6).
- **Testul nu are distribuția reală.** Fiind stratificat, conține mai multe comentarii jignitoare decât realitatea.
  Reponderarea pe straturi (secțiunea 5.4) corectează acest lucru, dar numai aproximativ: straturile sunt definite
  prin cuvinte-cheie, iar testul reponderat valorează cât aproximativ 240 de comentarii aleatorii.
- **Fără contextul postării.** Modelele văd doar textul comentariului, nu și imaginea sau videoclipul comentat.

## Reproducere

| Pas | Comandă |
|---|---|
| Împărțirea datelor | `python scripts/make_splits.py` |
| TF-IDF și variantele lui | `python scripts/train_tfidf.py` |
| BERT pentru română | `python scripts/train_transformer.py --model dumitrescustefan/bert-base-romanian-cased-v1 --seed 1` (și 2, 3) |
| XLM-R | `python scripts/train_transformer.py --model FacebookAI/xlm-roberta-base --seed 1` (și 2, 3) |
| Trucurile pentru BERT | `python scripts/train_transformer.py --lr 1e-5` (sau `--lr 3e-5`, `--class-weight balanced`) `--seed 1 --out <fișier>` |
| Scoruri și matrice de confuzie | `python scripts/evaluate_llm_labels.py --manual data/splits/test.jsonl --model <nume> <predicții> --disagreements data/splits/disagreements.jsonl` |
| Intervale de încredere | `python scripts/compare_models.py --a <predicții A> --b <predicții B> --split test` |
| Comentarii aproape identice | `python scripts/near_duplicates.py <nume>=<predicții,...>` |
| Media seed-urilor, praguri | `python scripts/combine_predictions.py <predicții...> [--tune-thresholds] --out <fișier>` |
| Augmentare | `python scripts/augment.py noise` (și `backtranslation`; `llm-batches` + sub-agenți Claude + `llm-collect`) |
| Raportul de asemănare | `python scripts/train_transformer.py --save models/judge --out <fișier>`, apoi `python scripts/augmentation_report.py` |
| BERT cu augmentare | `python scripts/train_transformer.py --augment data/augmentation/<metodă>_filtered.jsonl --seed 1 --out <fișier>` |
| Eticheta + ținta | `python scripts/train_transformer.py --target-weight 0.5 --seed 1 --out <fișier>` |
| Distribuția reală | `python scripts/compare_models.py --reweight --a <predicții A> --b <predicții B>` |
| Robustețe | `python scripts/robustness.py <nume>=<predicții,...> opus=data/robustness/traps_opus.jsonl` |
| Greșeli comune cu Opus, predicție selectivă | `python scripts/analyze_errors.py <predicții>` |

Scorurile tuturor rulărilor sunt în `results/results.csv`, iar predicțiile în `results/predictions/`. Predicțiile lui
Opus pe test sunt în `data/annotation/llm/test_opus.jsonl`, iar pe audit în `data/comments_labeled.jsonl`.
