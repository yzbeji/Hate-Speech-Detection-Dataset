# Annotation guidelines

Derived from the 100 manually labeled **dev** comments (`split = dev` in `data/annotation/manual_labels.jsonl`).
The 450 **test** comments were not used to write these rules; models are evaluated on them.

Label by the **form** of the message and **who it targets**, not by the opinion expressed.

## Labels

### `offensive`: explicitly insulting language

The comment contains explicitly insulting words or phrasing, whoever the target is (a person, a politician, a group):
- direct insults: *prost, cretin, handicapat, jigodie, nenorocit, ipocritule, tâmpitul Europei, scârbă*;
- swearing and sexual vulgarity aimed at someone: *sa te luăm în p...*, *du-te în p... mea*;
- slurs for a group: *poponari, bulangii, sodomitule, Țigankov, pseudo-comunitatea lgbt*;
- describing a group as sick or deviant: *deviațiile trebuie tratate psihologic*;
- threats and calls to violence: *trebuie ars tot căminul*, *v-aș împușca pe toți*;
- macabre irony about people's suffering or death: *foarte fericiți în Ucraina pe post de cadavre 😂*.

Examples: "Bă ești prost? Ce dreaku te bagi în seamă?" · "Poponarii nu au dreptul să înfieze copii" ·
"Baaaa daca as fi fost acolo si as fi avut o mitraliera va impuscam pe toti ce sustineti si sunteti LGBT".

### `hate_speech`: hostility and contempt toward a collective or a public figure

The comment expresses hatred, contempt, outrage or shame toward politicians, parties, institutions, a people
or an ideological camp. It does not need to contain insults:
- outrage and disappointment at politicians: *Rușineeee*, *Să-ți fie rușine Nicușor!!!*, *îmi pare rău că te-am votat*;
- attacks on parties, "the system", the press: *Muie sistemului și ProTV!*, *partidul vostru de spălați pe creier*;
- contempt or negative generalizations about a whole people, nation or ethnic group, **even with insults**:
  *SUA e o țară plină de imbecili*, *nenorociții ăștia de francezi*, *familia lor [rromi] e de vină*;
- attacks on the opposite camp in LGBT debates, from either side: *homofobii nu au niciun argument, doar ură*;
- contempt for the political class as a whole: *jeguri penale... dezaxați mintal*, *ce naiba ne facem cu atâția proști și corupți în politică*.

### `neutral`: no hostility

Support, questions, arguments, information, jokes, emoji. Also:
- a vulgar exclamation with no target: *Căcat*;
- disgust at an image, not at people: *Niște imagini scârboase*;
- disagreement expressed without an attack.

## Precedence rules

1. Contempt toward a **whole people, nation or ethnic group** → `hate_speech`, even if it contains insults.
2. Otherwise, an **explicit insult, slur, threat or macabre irony** → `offensive`, even when aimed at a politician
   ("Da anticipate cretinule handicapatule…" → `offensive`).
3. Otherwise, **hostility toward a collective or public figure** without insults → `hate_speech`.
4. Otherwise → `neutral`.

A slur used in passing ("Bulangii dorm mult, este? 😂") is still `offensive` (rule 2).

## Target (`target`)

Optional, in English: `person`, `none`, `group:roma`, `group:LGBT`, `group:hungarians`, `group:ukrainians`,
`group:jews`, `group:women`, `group:religious`, `group:ethnic-other`, `group:political`, or another value in the same style.

## Note on the definitions

These definitions differ from [data-proposal.md](data-proposal.md), where `hate_speech` means attacks on a group based on
a protected characteristic (ethnicity, sexual orientation, gender, religion). The literature usually uses that narrower
sense, so the difference must be stated in the dataset documentation.
