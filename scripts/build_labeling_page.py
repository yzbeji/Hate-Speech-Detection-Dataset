"""Build a self-contained HTML page for labeling the manual sample in a browser.

The page embeds the selected comments, saves progress in the browser (localStorage) and exports the
labels as a JSON file. It needs no server and no internet connection: open it straight from disk.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

TEMPLATE = r"""<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="utf-8">
<title>Etichetare comentarii</title>
<style>
  :root { --bg:#f6f6f4; --card:#fff; --ink:#1d1d1b; --mute:#6b6b66; --line:#e2e2dc;
          --neutral:#3b7d4f; --offensive:#c27a12; --hate:#b3261e; --accent:#2f5fb3; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 system-ui, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
  header { position:sticky; top:0; background:var(--card); border-bottom:1px solid var(--line);
           padding:10px 20px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; z-index:2; }
  header h1 { font-size:16px; margin:0; }
  .bar { flex:1; min-width:160px; height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
  .bar > div { height:100%; background:var(--accent); width:0; }
  .counts span { margin-right:10px; font-variant-numeric:tabular-nums; }
  main { max-width:900px; margin:20px auto; padding:0 20px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:20px; }
  .meta { color:var(--mute); font-size:13px; display:flex; gap:14px; flex-wrap:wrap; margin-bottom:12px; }
  .parent { border-left:3px solid var(--line); padding:6px 12px; color:var(--mute); margin-bottom:12px;
            white-space:pre-wrap; font-size:14px; }
  .parent b { color:var(--ink); font-weight:600; }
  .text { font-size:19px; white-space:pre-wrap; word-wrap:break-word; margin:8px 0 20px; }
  .labels { display:flex; gap:10px; flex-wrap:wrap; }
  .labels button { flex:1; min-width:150px; padding:12px; font-size:15px; border-radius:6px; cursor:pointer;
                   background:var(--card); border:2px solid var(--line); color:var(--ink); }
  .labels button kbd { color:var(--mute); margin-right:6px; }
  .labels button[data-l=neutral].on   { border-color:var(--neutral);   background:#e8f3eb; }
  .labels button[data-l=offensive].on { border-color:var(--offensive); background:#fbf0de; }
  .labels button[data-l=hate_speech].on { border-color:var(--hate);    background:#f9e3e1; }
  label.f { display:block; margin-top:16px; font-size:13px; color:var(--mute); }
  input[type=text], textarea { width:100%; font:inherit; padding:8px; border:1px solid var(--line); border-radius:6px; }
  textarea { min-height:60px; resize:vertical; }
  .chips { display:flex; gap:6px; flex-wrap:wrap; margin-top:6px; }
  .chips button { font-size:12px; padding:3px 8px; border-radius:12px; border:1px solid var(--line);
                  background:var(--card); cursor:pointer; }
  .chips button.on { border-color:var(--accent); background:#e6edf9; }
  nav { display:flex; gap:8px; margin-top:20px; flex-wrap:wrap; align-items:center; }
  nav button, header button { padding:8px 14px; border-radius:6px; border:1px solid var(--line);
                              background:var(--card); cursor:pointer; font:inherit; }
  nav .primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  nav input { width:80px; }
  .help { color:var(--mute); font-size:13px; margin-top:16px; }
  .saved { color:var(--mute); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>Etichetare</h1>
  <div class="bar"><div id="bar"></div></div>
  <div class="counts" id="counts"></div>
  <button id="export">Exportă etichetele (JSON)</button>
  <button id="import">Importă…</button>
  <input type="file" id="file" accept=".json" hidden>
</header>
<main>
  <div class="card">
    <div class="meta" id="meta"></div>
    <div class="parent" id="parent" hidden></div>
    <div class="text" id="text"></div>
    <div class="labels" id="labels">
      <button data-l="neutral"><kbd>1</kbd>neutral</button>
      <button data-l="offensive"><kbd>2</kbd>offensive</button>
      <button data-l="hate_speech"><kbd>3</kbd>hate_speech</button>
    </div>
    <label class="f" for="target">Țintă (pe cine vizează)</label>
    <input type="text" id="target" list="targets" placeholder="ex: person, group:roma, none (sau scrie altceva, în engleză)">
    <datalist id="targets"></datalist>
    <div class="chips" id="chips"></div>
    <label class="f" for="notes">Note (de ce, mai ales la cazurile la limită)</label>
    <textarea id="notes"></textarea>
    <nav>
      <button id="prev">← Înapoi</button>
      <button id="next" class="primary">Următorul →</button>
      <button id="skip">Următorul neetichetat</button>
      <span>Mergi la nr. <input type="number" id="goto" min="1"></span>
      <span class="saved" id="saved"></span>
    </nav>
  </div>
  <p class="help">Taste: <b>1</b>/<b>2</b>/<b>3</b> alege eticheta și trece mai departe ·
    <b>←</b>/<b>→</b> navighează · <b>N</b> următorul neetichetat.
    Progresul se salvează automat în acest browser. Exportă din când în când, ca rezervă.</p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const ITEMS = JSON.parse(document.getElementById('data').textContent);
const KEY = '__KEY__';
const TARGETS = ['person','none','group:roma','group:LGBT','group:hungarians','group:ukrainians','group:jews',
                 'group:women','group:religious','group:ethnic-other','group:political'];
let state = JSON.parse(localStorage.getItem(KEY) || '{"pos":0,"labels":{}}');
const $ = id => document.getElementById(id);

function rec(id) { return state.labels[id] || (state.labels[id] = {label:'', target:'', notes:''}); }
function save() {
  state.labels = Object.fromEntries(Object.entries(state.labels).filter(([,v]) => v.label || v.target || v.notes));
  localStorage.setItem(KEY, JSON.stringify(state));
  $('saved').textContent = 'salvat ' + new Date().toLocaleTimeString();
}
function render() {
  const it = ITEMS[state.pos], r = state.labels[it.id] || {};
  $('meta').textContent = '';
  for (const t of [`nr. ${state.pos + 1} / ${ITEMS.length}`, it.id, 'postare ' + it.post_hash,
                   it.is_reply ? 'răspuns' : 'comentariu principal']) {
    const s = document.createElement('span'); s.textContent = t; $('meta').append(s);
  }
  $('parent').hidden = !it.parent_text;
  $('parent').textContent = '';
  if (it.parent_text) {
    const b = document.createElement('b'); b.textContent = 'Răspunde la: ';
    $('parent').append(b, it.parent_text);
  }
  $('text').textContent = it.text;
  for (const b of $('labels').children) b.classList.toggle('on', b.dataset.l === r.label);
  $('target').value = r.target || '';
  $('notes').value = r.notes || '';
  for (const b of $('chips').children) b.classList.toggle('on', b.textContent === r.target);
  const done = ITEMS.filter(i => state.labels[i.id]?.label);
  $('bar').style.width = (100 * done.length / ITEMS.length) + '%';
  const c = {neutral:0, offensive:0, hate_speech:0};
  for (const i of done) c[state.labels[i.id].label]++;
  $('counts').textContent = `${done.length}/${ITEMS.length} · neutral ${c.neutral} · offensive ${c.offensive} · hate_speech ${c.hate_speech}`;
}
function go(p) { state.pos = Math.max(0, Math.min(ITEMS.length - 1, p)); save(); render(); window.scrollTo(0, 0); }
function nextUnlabeled() {
  for (let k = 1; k <= ITEMS.length; k++) {
    const p = (state.pos + k) % ITEMS.length;
    if (!state.labels[ITEMS[p].id]?.label) return go(p);
  }
  alert('Toate comentariile sunt etichetate. Nu uita să exporți.');
}
function setLabel(l, advance) {
  const from = state.pos;
  rec(ITEMS[from].id).label = l; save(); render();
  if (advance) setTimeout(() => { if (state.pos === from) go(from + 1); }, 150);
}

for (const t of TARGETS) {
  const o = document.createElement('option'); o.value = t; $('targets').append(o);
  const b = document.createElement('button'); b.textContent = t; b.type = 'button';
  b.onclick = () => { rec(ITEMS[state.pos].id).target = t; save(); render(); };
  $('chips').append(b);
}
for (const b of $('labels').children) b.onclick = () => setLabel(b.dataset.l, false);
$('target').oninput = e => { rec(ITEMS[state.pos].id).target = e.target.value.trim(); save(); };
$('notes').oninput = e => { rec(ITEMS[state.pos].id).notes = e.target.value; save(); };
$('prev').onclick = () => go(state.pos - 1);
$('next').onclick = () => go(state.pos + 1);
$('skip').onclick = nextUnlabeled;
$('goto').onchange = e => go(parseInt(e.target.value, 10) - 1);
document.addEventListener('keydown', e => {
  if (['INPUT', 'TEXTAREA'].includes(e.target.tagName)) { if (e.key === 'Escape') e.target.blur(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === '1') setLabel('neutral', true);
  else if (e.key === '2') setLabel('offensive', true);
  else if (e.key === '3') setLabel('hate_speech', true);
  else if (e.key === 'ArrowRight') go(state.pos + 1);
  else if (e.key === 'ArrowLeft') go(state.pos - 1);
  else if (e.key === 'n' || e.key === 'N') nextUnlabeled();
});
$('export').onclick = () => {
  const rows = ITEMS.filter(i => state.labels[i.id]).map(i => ({id: i.id, ...state.labels[i.id]}));
  const blob = new Blob([JSON.stringify({exported_at: new Date().toISOString(), total: ITEMS.length, labels: rows}, null, 1)],
                        {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = KEY + '_labels.json'; a.click();
};
$('import').onclick = () => $('file').click();
$('file').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const data = JSON.parse(await f.text());
  if (!confirm(`Import ${data.labels.length} etichete? Cele existente pentru aceleași id-uri vor fi înlocuite.`)) return;
  for (const r of data.labels) state.labels[r.id] = {label: r.label || '', target: r.target || '', notes: r.notes || ''};
  save(); render();
};
render();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/comments.jsonl"))
    parser.add_argument("--selection", type=Path, default=Path("data/annotation/manual_15pct_selection.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/annotation/manual_15pct.html"))
    args = parser.parse_args()

    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {r["id"]: r for r in records}
    with args.selection.open(encoding="utf-8") as f:
        ids = [row["id"] for row in csv.DictReader(f)]
    items = []
    for i in ids:
        r = by_id[i]
        parent = by_id.get(r.get("parent_id") or "", {}).get("text", "")
        items.append({"id": i, "post_hash": r["post_hash"], "is_reply": r["is_reply"], "parent_text": parent,
                      "text": r["text"]})
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.replace("__KEY__", args.out.stem).replace("__DATA__", data)
    args.out.write_text(html, encoding="utf-8")
    print(f"{len(items)} comments -> {args.out}")


if __name__ == "__main__":
    main()
