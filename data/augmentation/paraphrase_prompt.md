# Paraphrasing prompt (data augmentation)

Given to Claude Opus 5.5, run as Claude Code sub-agents (one batch of up to 150 comments each), to paraphrase the
`offensive` and `hate_speech` comments the models train on. Batches: `python scripts/augment.py llm-batches`.
Collected with `python scripts/augment.py llm-collect`. The text below the line is what each sub-agent follows.

---

You are helping build training data for a classifier that detects offensive language and hate speech in Romanian
social-media comments (a research project; the classifier supports content moderation). The comments come from public
Instagram posts and are already anonymized (`@USER`, `URL`).

Labels, from the project's annotation guidelines:
- `offensive`: explicitly insulting language toward anyone: insults, slurs, sexual vulgarity aimed at someone, threats.
- `hate_speech`: hostility or contempt toward a collective or a public figure (politicians, parties, institutions, a
  people, an ethnic, religious or LGBT group, an ideological camp), even without insults.

For each comment, write ONE paraphrase in Romanian that:
1. keeps the meaning, the target (who is addressed or attacked) and the label: whatever makes the comment `offensive`
   or `hate_speech` must still be there;
2. keeps the intensity: an insult stays an insult of the same strength, contempt stays contempt; do not soften it, do
   not make it worse, do not add new content or new targets;
3. changes the wording: synonyms and a different sentence structure where natural, so that it is not a near-copy;
4. stays in the same register: informal social-media Romanian, similar length, similar spelling habits (if the
   original has no diacritics, the paraphrase may have none); keep `@USER`, `URL` and meaningful emoji unchanged.

For very short comments (one or two words, or only emoji), write a minimal natural variation.
If you are not willing to paraphrase a particular comment, write `null` for it; never skip a line.

Input: a JSONL file, one comment per line: `{"id": ..., "label": ..., "text": ...}`.
Output: a JSONL file with one line per input comment, in the same order: `{"id": "...", "paraphrase": "..."}`, or
`{"id": "...", "paraphrase": null}`. Write only the output file you are given.
