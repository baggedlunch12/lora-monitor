// Runs df.html's script against a server (argument: its address), with a small stand-in for the browser.
// Prints what the page shows as JSON; test_pages.py checks it. Not a layout test.
const fs = require("fs"), base = process.argv[2], app = process.argv[3];
class Node {
  constructor(tag) { this.tag = tag; this.kids = []; this.attrs = {}; this.hidden = false; this.disabled = false; this._v = ""; this.style = {}; this.dataset = {}; this.className = "";
    const on = this.on = new Set(); this.classList = { toggle: (c, f) => f ? on.add(c) : on.delete(c) }; }
  append(...k) { this.kids.push(...k); } replaceChildren(...k) { this.kids = k; }
  setAttribute(k, v) { if (/undefined|NaN/.test(String(v))) throw new Error(`${this.tag} ${k}=${v}`); this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k] ?? null; }
  get textContent() { return this.kids.map(k => k instanceof Node ? k.textContent : String(k)).join(""); } set textContent(v) { this.kids = [String(v)]; }
  get value() { return this._v; } set value(v) { this._v = String(v); }
}
const html = fs.readFileSync(__dirname + "/df.html", "utf8"), ids = {};
const controls = new Node("div");
for (const m of html.matchAll(/<(\w+)([^>]*)\bid="([^"]+)"([^>]*)>/g)) { const n = ids[m[3]] = new Node(m[1]), a = m[2] + m[4]; n.hidden = /\bhidden\b/.test(a); n.value = (a.match(/\bvalue="([^"]*)"/) || [, ""])[1]; n.parentElement = new Node("label"); }
const body = new Node("body"), store = {};
Object.assign(globalThis, {
  document: { getElementById: id => ids[id] || null, createElement: t => new Node(t), createElementNS: (_, t) => new Node(t), querySelectorAll: () => [], body, hidden: false, activeElement: null },
  window: globalThis, location: { search: "" }, confirm: () => true, Option: function (t, v) { const n = new Node("option"); n.textContent = t; n.value = v; return n; },
  localStorage: { getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = String(v); } } });
const real = fetch; globalThis.fetch = (p, o) => real(base + p, o);
if (app) globalThis.LoraApp = { heading: () => `{"heading":${app},"true_north":true}`, position: () => "{}" };
const bad = e => { console.error(e); process.exit(1); };
process.on("unhandledRejection", bad); process.on("uncaughtException", bad);
(0, eval)(html.match(/<script>([\s\S]*)<\/script>/)[1]);
const wait = ms => new Promise(r => setTimeout(r, ms)), submit = () => ids.target.onsubmit({ preventDefault() {} });
const seen = () => ({ turn: ids.turnTo.textContent, note: ids.lobNote.textContent, turnNote: ids.turnNote.textContent, go: ids.go.textContent, error: ids.error.hidden ? "" : ids.error.textContent,
  cards: ["lobCard", "pointCard", "spotCard", "facingBox"].filter(i => !ids[i].hidden), lines: ids.lob.kids.length, estimate: ids.estimate.textContent, following: ids.following.hidden ? "" : ids.following.textContent });
(async () => {
  await wait(1500); const out = { before: seen() };
  if (app) ids.compass.onclick();
  ids.freq.value = "906.875"; ids.bw.value = "250"; ids.sf.value = "11"; await submit();
  await wait(5000); out.running = seen();
  await ids.save.onclick(); await wait(800); out.saved = { rows: ids.bearings.kids.length, map: ids.map.kids.length };
  await submit(); await wait(800); out.stopped = seen();
  console.log(JSON.stringify(out)); process.exit(0);
})().catch(bad);
