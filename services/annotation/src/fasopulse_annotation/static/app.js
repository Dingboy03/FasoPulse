// FasoPulse — interface d'annotation.
// Règle de sécurité : tout texte venant des données est inséré avec textContent, jamais innerHTML.
"use strict";

const COLORS = { favorable: "var(--fav)", defavorable: "var(--def)", neutre: "var(--neu)", hors_sujet: "var(--hs)" };
const KEY_POSITION = { "1": "favorable", "2": "defavorable", "3": "neutre", "4": "hors_sujet" };
const LABELS = { favorable: "Favorable", defavorable: "Défavorable", neutre: "Neutre", hors_sujet: "Hors-sujet" };

const S = { state: null, art: null, cur: 0, draft: null, statsOpen: false };
const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

function fmtDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return d.toLocaleDateString("fr-FR", { day: "numeric", month: "short", year: "numeric" }) + " " +
         d.toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit", timeZone: "UTC" });
}

function shortAuthor(a) { return a ? "auteur " + a.slice(-4) : "anonyme"; }

// ------------------------------------------------------------------ chargement
async function loadState() {
  S.state = await api("/api/state");
  const jump = $("jump");
  jump.replaceChildren();
  S.state.articles.forEach((a) => {
    const o = el("option", null, `${a.index + 1}. ${a.split === "test" ? "[TEST] " : ""}${a.title.slice(0, 60)} (${a.done}/${a.total})`);
    o.value = a.index;
    jump.appendChild(o);
  });
}

async function openArticle(i) {
  if (!S.state.articles.length) { $("title").textContent = "Plan vide."; return; }
  i = Math.max(0, Math.min(i, S.state.articles.length - 1));
  S.art = await api(`/api/article?i=${i}`);
  $("jump").value = i;
  const first = S.art.comments.findIndex((c) => !c.annotation);
  S.cur = first === -1 ? 0 : first;
  renderArticle();
  selectComment(S.cur, first === -1);
}

// ------------------------------------------------------------------ affichage
function renderArticle() {
  const a = S.art, p = a.post;
  const split = $("split");
  split.className = a.split;
  split.textContent = a.split === "test" ? "Test gelé — à l'aveugle" : "Entraînement";
  $("section").textContent = p.section || "rubrique inconnue";
  $("title").textContent = p.title;
  $("meta").textContent = [p.published_at ? fmtDate(p.published_at) : "date inconnue",
                           p.hierarchy === "nested" ? "fils de réponses connus" : "fils inconnus",
                           `${a.comments.length} commentaires`].join(" · ");
  $("body").textContent = p.text;
  $("target").value = a.note ? a.note.target : "";
  $("unusable").checked = !!(a.note && a.note.unusable);

  const list = $("list");
  list.replaceChildren();
  a.comments.forEach((c, idx) => {
    const card = el("article", "c" + (c.annotation ? " annotated" : ""));
    card.dataset.idx = idx;
    card.style.marginLeft = Math.min(c.depth, 4) * 22 + "px";
    const head = el("div", "head");
    head.append(el("span", null, `#${idx + 1}`), el("span", null, shortAuthor(c.author)), el("span", null, fmtDate(c.created_at)));
    const tag = el("span", "tag");
    head.appendChild(tag);
    card.appendChild(head);
    if (c.parent) {
      const par = el("div", "parent");
      par.append(el("b", null, `↳ en réponse à ${shortAuthor(c.parent.author)} : `), document.createTextNode(c.parent.text));
      card.appendChild(par);
    }
    card.appendChild(el("div", "text", c.text));
    const opts = el("div", "opts");
    Object.entries(LABELS).forEach(([v, label], k) => {
      const b = el("button", "opt " + v, `${k + 1} ${label}`);
      b.dataset.pos = v;
      b.addEventListener("click", (ev) => { ev.stopPropagation(); setPosition(v); });
      opts.appendChild(b);
    });
    ["ironie", "toxique"].forEach((f) => {
      const b = el("button", "opt flag", f === "ironie" ? "I ironie" : "T toxique");
      b.dataset.flag = f;
      b.addEventListener("click", (ev) => { ev.stopPropagation(); toggle(f); });
      opts.appendChild(b);
    });
    card.appendChild(opts);
    card.addEventListener("click", () => selectComment(idx));
    list.appendChild(card);
    paintTag(idx);
  });
  $("done").hidden = true;
  renderProgress();
}

function paintTag(idx) {
  const c = S.art.comments[idx];
  const card = $("list").children[idx];
  const tag = card.querySelector(".tag");
  if (c.annotation) {
    const extra = [c.annotation.ironie ? "ironie" : "", c.annotation.toxique ? "toxique" : ""].filter(Boolean).join(", ");
    tag.textContent = LABELS[c.annotation.position] + (extra ? ` · ${extra}` : "");
    tag.className = "tag lab-" + c.annotation.position;
    card.classList.add("annotated");
  } else { tag.textContent = ""; tag.className = "tag"; }
}

function renderProgress() {
  const arts = S.state.articles, a = S.art;
  const done = a.comments.filter((c) => c.annotation).length;
  const finished = arts.filter((x) => x.complete).length;
  const p = $("progress");
  p.replaceChildren(
    document.createTextNode("Article "), el("b", null, `${a.index + 1}/${a.count}`),
    document.createTextNode(` · commentaires de l'article `), el("b", null, `${done}/${a.comments.length}`),
    document.createTextNode(` · articles terminés `), el("b", null, `${finished}/${arts.length}`));
}

function selectComment(idx, showDoneIfAll) {
  const cards = $("list").children;
  if (!cards.length) { $("done").hidden = false; return; }
  idx = Math.max(0, Math.min(idx, cards.length - 1));
  [...cards].forEach((c) => c.classList.remove("cur"));
  S.cur = idx;
  const c = S.art.comments[idx];
  S.draft = c.annotation ? { ...c.annotation } : { position: null, ironie: false, toxique: false };
  cards[idx].classList.add("cur");
  cards[idx].scrollIntoView({ block: "center", behavior: "smooth" });
  paintDraft();
  $("done").hidden = !(showDoneIfAll && S.art.comments.every((x) => x.annotation));
}

function paintDraft() {
  const card = $("list").children[S.cur];
  if (!card) return;
  card.querySelectorAll(".opt[data-pos]").forEach((b) => b.classList.toggle("on", b.dataset.pos === S.draft.position));
  card.querySelectorAll(".opt[data-flag]").forEach((b) => b.classList.toggle("on", !!S.draft[b.dataset.flag]));
}

// ------------------------------------------------------------------ actions
function setPosition(v) { S.draft.position = v; paintDraft(); }
function toggle(f) { S.draft[f] = !S.draft[f]; paintDraft(); }

function flash(msg) { $("saved").textContent = msg; setTimeout(() => { if ($("saved").textContent === msg) $("saved").textContent = ""; }, 2500); }

async function validate() {
  const allDone = S.art.comments.every((c) => c.annotation);
  if (!$("done").hidden && allDone) return nextArticle();
  if (!S.draft || !S.draft.position) { flash("Choisir d'abord une position (1-4)"); return; }
  const c = S.art.comments[S.cur];
  try {
    await api("/api/annotate", { comment_id: c.comment_id, ...S.draft });
  } catch (e) { flash("Erreur : " + e.message); return; }
  c.annotation = { ...S.draft };
  paintTag(S.cur);
  updateStateEntry();
  flash("enregistré ✓");
  const next = S.art.comments.findIndex((x, k) => k > S.cur && !x.annotation);
  const anyLeft = S.art.comments.findIndex((x) => !x.annotation);
  if (next !== -1) selectComment(next);
  else if (anyLeft !== -1) selectComment(anyLeft);
  else { selectComment(S.cur, true); $("done").hidden = false; }
  renderProgress();
}

function updateStateEntry() {
  const entry = S.state.articles[S.art.index];
  entry.done = S.art.comments.filter((c) => c.annotation).length;
  entry.complete = entry.unusable || (entry.total > 0 && entry.done === entry.total);
  const opt = $("jump").options[S.art.index];
  if (opt) opt.textContent = `${entry.index + 1}. ${entry.split === "test" ? "[TEST] " : ""}${entry.title.slice(0, 60)} (${entry.done}/${entry.total})`;
}

async function saveNote() {
  const prev = S.art.note || { target: "", unusable: false };
  if (prev.target === $("target").value.trim().replace(/\s+/g, " ") && prev.unusable === $("unusable").checked) return;
  try {
    const r = await api("/api/note", { post_id: S.art.post.post_id, target: $("target").value, unusable: $("unusable").checked });
    S.art.note = r.note;
    const entry = S.state.articles[S.art.index];
    entry.unusable = r.note.unusable;
    updateStateEntry();
    renderProgress();
    flash("note d'article enregistrée ✓");
  } catch (e) { flash("Erreur : " + e.message); }
}

function nextArticle() { return openArticle(S.art.index + 1); }
function prevArticle() { return openArticle(S.art.index - 1); }

// ------------------------------------------------------------------ statistiques
async function toggleStats(force) {
  S.statsOpen = force === undefined ? !S.statsOpen : force;
  $("statsPanel").hidden = !S.statsOpen;
  if (!S.statsOpen) return;
  const st = await api("/api/stats");
  const body = $("statsBody");
  body.replaceChildren();
  const grid = el("div", "grid");
  for (const [split, s] of Object.entries(st.splits)) {
    const box = el("div", "box");
    box.appendChild(el("h3", null, split === "test" ? "Test gelé" : "Entraînement"));
    box.appendChild(el("div", "big", `${s.annotes} / ${s.commentaires}`));
    box.appendChild(el("div", "muted", `commentaires · ${s.articles_finis}/${s.articles} articles terminés`));
    const total = Object.values(s.positions).reduce((x, y) => x + y, 0) || 1;
    for (const [pos, n] of Object.entries(s.positions)) {
      const row = el("div", "bar");
      const track = el("div", "track"), fill = el("div", "fill");
      fill.style.width = (100 * n / total) + "%";
      fill.style.background = COLORS[pos];
      track.appendChild(fill);
      row.append(el("span", null, LABELS[pos]), track, el("span", null, `${Math.round(100 * n / total)} %`));
      box.appendChild(row);
    }
    box.appendChild(el("div", "muted", `ironie ${s.ironie} · toxique ${s.toxique}`));
    grid.appendChild(box);
  }
  const r = st.rythme, rbox = el("div", "box");
  rbox.style.gridColumn = "1 / -1";
  rbox.appendChild(el("h3", null, "Rythme"));
  rbox.appendChild(el("div", null,
    `Aujourd'hui : ${r.aujourd_hui} · dernière heure : ${r.derniere_heure} · ` +
    `${r.secondes_par_commentaire ?? "–"} s par commentaire · temps actif ${r.temps_actif_min} min · ` +
    `reste ≈ ${r.restant_estime_h ?? "–"} h`));
  grid.appendChild(rbox);
  body.appendChild(grid);
}

// ------------------------------------------------------------------ clavier
document.addEventListener("keydown", (ev) => {
  const inField = ev.target === $("target");
  if (ev.key === "Escape") {
    if (S.statsOpen) return toggleStats(false);
    if (inField) { ev.target.blur(); return; }
  }
  if (inField) {
    if (ev.key === "Enter") { ev.preventDefault(); ev.target.blur(); }
    return;
  }
  if (ev.target === $("jump") || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const k = ev.key.length === 1 ? ev.key.toLowerCase() : ev.key;
  if (S.statsOpen && k !== "s") return;
  if (KEY_POSITION[k]) { setPosition(KEY_POSITION[k]); }
  else if (k === "i") toggle("ironie");
  else if (k === "t") toggle("toxique");
  else if (k === "Enter") validate();
  else if (k === "ArrowDown" || k === "j") selectComment(S.cur + 1);
  else if (k === "ArrowUp" || k === "k") selectComment(S.cur - 1);
  else if (k === "n" || k === "PageDown") nextArticle();
  else if (k === "p" || k === "PageUp") prevArticle();
  else if (k === "s") toggleStats();
  else if (k === "c") $("target").focus();
  else if (k === "x") { $("unusable").checked = !$("unusable").checked; saveNote(); }
  else return;
  ev.preventDefault();
});

$("target").addEventListener("blur", saveNote);
$("unusable").addEventListener("change", saveNote);
$("jump").addEventListener("change", (ev) => { openArticle(Number(ev.target.value)); ev.target.blur(); });
$("statsBtn").addEventListener("click", () => toggleStats());
$("statsPanel").addEventListener("click", (ev) => { if (ev.target === $("statsPanel")) toggleStats(false); });

loadState().then(() => openArticle(S.state.resume)).catch((e) => { $("title").textContent = "Erreur : " + e.message; });
