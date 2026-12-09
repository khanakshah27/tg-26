/* TrustGuard-NIDS single-page app — vanilla JS, no build step, no external libraries. */
"use strict";

// ---------------------------------------------------------------- helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 0) => (v == null ? "–" : (v * 100).toFixed(d) + "%");
const num = (v, d = 1) => (v == null ? "–" : Number(v).toFixed(d));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts, body: opts.body ? JSON.stringify(opts.body) : undefined });
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (e) {}
    const err = new Error(msg); err.status = res.status; throw err;
  }
  return res.json();
}
function toast(msg, ms = 3200) {
  const t = document.createElement("div"); t.className = "toast"; t.textContent = msg; document.body.appendChild(t);
  setTimeout(() => t.remove(), ms);
}
const tip = (text) => `<span class="tip" tabindex="0" data-tip="${esc(text)}">?</span>`;

const I = {
  eye: '<svg viewBox="0 0 24 24"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>',
  scale: '<svg viewBox="0 0 24 24"><path d="M12 3v18M7 21h10M5 7h14"/><path d="M5 7l-3 7a3.5 3.5 0 006 0zM19 7l-3 7a3.5 3.5 0 006 0z"/></svg>',
  search: '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5M8.5 11l2 2 3.5-4"/></svg>',
  refresh: '<svg viewBox="0 0 24 24"><path d="M20 12a8 8 0 01-14.3 4.9M4 12a8 8 0 0114.3-4.9"/><path d="M20 4v4.5h-4.5M4 20v-4.5h4.5"/></svg>',
  shield: '<svg viewBox="0 0 24 24"><path d="M12 3l8 3v6c0 5-3.4 8.7-8 10-4.6-1.3-8-5-8-10V6z"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/></svg>',
  alert: '<svg viewBox="0 0 24 24"><path d="M12 3l10 18H2z"/><path d="M12 10v5M12 18h.01"/></svg>',
  info: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/></svg>',
  check: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.5"/></svg>',
  book: '<svg viewBox="0 0 24 24"><path d="M4 5a2 2 0 012-2h13v16H6a2 2 0 00-2 2z"/><path d="M4 21V5M9 8h6M9 12h6"/></svg>',
  flask: '<svg viewBox="0 0 24 24"><path d="M9 3h6M10 3v6L4.5 19a1.5 1.5 0 001.3 2.2h12.4a1.5 1.5 0 001.3-2.2L14 9V3M7.5 15h9"/></svg>',
  play: '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l13-7.5z"/></svg>',
  stop: '<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>',
  empty: '<svg viewBox="0 0 24 24"><path d="M3 7l9-4 9 4v10l-9 4-9-4z"/><path d="M3 7l9 4 9-4M12 11v10"/></svg>',
};
const FAMILY_COLOR = { Benign: "mint", DoS: "rose", DDoS: "rose", PortScan: "peach", BruteForce: "peach", WebExploit: "rose", Botnet: "peri" };
const FAMILY_PLAIN = {
  Benign: "Normal traffic", DoS: "Overload attack", DDoS: "Flood from many sources", PortScan: "Port scan",
  BruteForce: "Password guessing", WebExploit: "Website attack", Botnet: "Infected machine calling home",
};
const SOURCE_PLAIN = { "mitre-attack": "MITRE ATT&CK", "cisa-kev": "CISA KEV", nvd: "NVD / CVE", "baseline-profile": "Normal-behaviour profile", "vendor-advisory": "Vendor advisory", community: "Community", unknown: "Unknown" };

// ---------------------------------------------------------------- charts
function lineChart({ series, labels, yMin = 0, yMax = 1, yFmt = (v) => pct(v), height = 250, bands = [], width = 640 }) {
  const P = { l: 46, r: 16, t: 14, b: 30 }, W = width, H = height;
  const iw = W - P.l - P.r, ih = H - P.t - P.b;
  const n = labels.length;
  const x = (i) => P.l + (n === 1 ? iw / 2 : (i * iw) / (n - 1));
  const y = (v) => P.t + ih - ((clamp(v, yMin, yMax) - yMin) / (yMax - yMin || 1)) * ih;
  let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="line chart">`;
  for (let g = 0; g <= 4; g++) {
    const v = yMin + ((yMax - yMin) * g) / 4, yy = y(v);
    s += `<line x1="${P.l}" x2="${W - P.r}" y1="${yy}" y2="${yy}" stroke="#E8EAF4"/><text x="${P.l - 8}" y="${yy + 4}" text-anchor="end">${yFmt(v)}</text>`;
  }
  bands.forEach((b, i) => { if (b && i > 0) s += `<rect x="${x(i - 1)}" y="${P.t}" width="${x(i) - x(i - 1)}" height="${ih}" fill="#FDEBF1" opacity=".75"/>`; });
  labels.forEach((l, i) => { s += `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${esc(l)}</text>`; });
  series.forEach((se) => {
    const pts = se.values.map((v, i) => (v == null ? null : [x(i), y(v)])).filter(Boolean);
    if (!pts.length) return;
    s += `<path d="${pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ")}" fill="none" stroke="${se.color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" ${se.dash ? 'stroke-dasharray="6 6"' : ""}/>`;
    pts.forEach((p, i) => { s += `<circle cx="${p[0]}" cy="${p[1]}" r="${i === pts.length - 1 ? 5 : 3.4}" fill="#fff" stroke="${se.color}" stroke-width="2.4"/>`; });
    const last = pts[pts.length - 1];
    s += `<text x="${Math.min(last[0] + 2, W - 6)}" y="${last[1] - 10}" text-anchor="${pts.length > 1 ? "end" : "middle"}" style="font-weight:700;fill:${se.color}">${yFmt(se.values[se.values.length - 1])}</text>`;
  });
  return s + "</svg>";
}
function ring(value, color, label) {
  const R = 48, C = 2 * Math.PI * R, off = C * (1 - clamp(value, 0, 1));
  return `<div class="ring"><svg width="112" height="112" viewBox="0 0 112 112"><circle cx="56" cy="56" r="${R}" fill="none" stroke="#EDEFF8" stroke-width="11"/>
  <circle cx="56" cy="56" r="${R}" fill="none" stroke="${color}" stroke-width="11" stroke-linecap="round" stroke-dasharray="${C}" stroke-dashoffset="${off}" style="transition:stroke-dashoffset .8s cubic-bezier(.2,.8,.2,1)"/></svg>
  <div class="t"><div><b>${pct(value)}</b><br><span>${esc(label)}</span></div></div></div>`;
}
const meter = (v, cls = "", lg = false) => `<div class="meter ${cls} ${lg ? "lg" : ""}"><i style="width:${clamp(v, 0, 1) * 100}%"></i></div>`;

// ---------------------------------------------------------------- app state / router
const S = { status: null, lab: { drift: 0.0, poison: "none", rate: 0.2, preset: "calm", history: [], last: null, running: false, autoplay: false, metric: "f1" },
            monitor: { rows: null, accuracy: null, share: 0.35, drift: 0.0, n: 24 }, results: null, resultsScn: null, libQuery: "" };
const routes = { "/": pageHome, "/lab": pageLab, "/monitor": pageMonitor, "/library": pageLibrary, "/log": pageLog, "/assistant": pageAssistant, "/redteam": pageRedteam, "/ai-eval": pageAiEval, "/results": pageResults, "/how": pageHow };
let renderToken = 0;

async function route() {
  const path = (location.hash.replace(/^#/, "") || "/").split("?")[0];
  const fn = routes[path] || pageHome;
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + path));
  const token = ++renderToken;
  const view = $("#view");
  view.scrollIntoView({ block: "start" });
  try { await fn(view, token); } catch (e) { if (token === renderToken) view.innerHTML = errorBox(e); }
  window.scrollTo(0, 0);
}
function errorBox(e) {
  return `<div class="card"><div class="callout rose">${I.alert}<div><b>Something went wrong.</b><p>${esc(e.message || e)}</p></div></div></div>`;
}
window.addEventListener("hashchange", route);

async function refreshStatus() {
  try { S.status = await api("/api/status"); } catch (e) { S.status = { ready: false, progress: "connecting…" }; }
  const f = $("#sidefoot"), st = S.status;
  if (st.ready) f.innerHTML = `<span class="dot"></span><b>Protected</b><br>Model v${st.model_version} · ${st.kb.eligible}/${st.kb.entries} library entries trusted${st.kb_poisoned ? ' · <span style="color:var(--rose-d);font-weight:700">library under attack</span>' : ""}<br>AI: ${esc(st.llm.active)}${st.llm.mock ? " (offline mock)" : ""}${st.lab_data.mock ? " · mock lab data" : ""}`;
  else f.innerHTML = `<span class="dot warn"></span><b>Warming up…</b><br>${esc(st.progress || "")}`;
  return st;
}
async function waitReady() {
  const ov = $("#overlay");
  let st = await refreshStatus();
  if (st.ready) return;
  ov.classList.remove("hidden");
  while (!st.ready) {
    if (st.error) { ov.innerHTML = `<div class="box"><h2>Couldn't start</h2><p class="muted sp-8">${esc(st.error)}</p></div>`; return; }
    ov.innerHTML = `<div class="box"><div class="brand-mark" style="margin:0 auto 18px;width:58px;height:58px;border-radius:18px;background:linear-gradient(140deg,var(--peri-m),var(--mint-m));display:grid;place-items:center"><svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#3B43B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l8 3v6c0 5-3.4 8.7-8 10-4.6-1.3-8-5-8-10V6z"/><path d="M8.5 12.5l2.5 2.5 4.5-5"/></svg></div>
      <h2>Getting TrustGuard ready</h2><p class="muted sp-8">The four guards are being trained on clean traffic: <b>${esc(st.progress)}</b>. This takes about 20–40 seconds.</p><div class="bar"><i></i></div></div>`;
    await sleep(1500); st = await refreshStatus();
  }
  ov.classList.add("hidden");
}

// ================================================================ HOME
async function pageHome(view) {
  const st = S.status || {};
  view.innerHTML = `
  <section class="hero fade">
    <div>
      <div class="eyebrow">Network security that learns safely</div>
      <h2>A security guard that keeps learning — <em>without being tricked</em> into learning the wrong thing.</h2>
      <p class="lead">Computer networks change all the time, so security systems must keep learning. But attackers can sneak fake examples into that learning. TrustGuard tells the difference between <b>normal change</b> and <b>sabotage</b>.</p>
      <div class="cta"><a class="btn btn-primary" href="#/lab">${I.play} Watch the 1-minute demo</a><a class="btn btn-ghost" href="#/how">How it works</a></div>
    </div>
    <div class="hero-art">${heroArt()}</div>
  </section>

  <div class="row wrap sp-24" style="gap:10px">
    <span class="chip"><span class="dot ${st.ready ? "" : "warn"}"></span>${st.ready ? "System ready" : "Starting…"}</span>
    <span class="chip">Model version <b>v${st.model_version ?? "–"}</b></span>
    <span class="chip">Trusted library entries <b>${st.kb ? st.kb.eligible + " / " + st.kb.entries : "–"}</b></span>
    <span class="chip">Samples held in quarantine <b>${st.quarantined_total ?? 0}</b></span>
  </div>

  <div class="sp-32"><div class="eyebrow">The problem in three steps</div><h3 style="font-size:22px;margin-bottom:22px">Why learning from new data is risky</h3></div>
  <div class="story" style="margin-top:0">
    <div class="card"><h3>Networks keep changing</h3><p>New apps, new habits, new attack tricks. A security system that never updates slowly stops working — like an antivirus that never gets new definitions.</p></div>
    <div class="card"><h3>Attackers poison the lessons</h3><p>If the system learns from new examples, an attacker can slip in <b>mislabeled</b> ones (“this attack is normal”) or add a secret <b>trigger</b> so their attack later walks right past the guard.</p></div>
    <div class="card"><h3>TrustGuard checks before it learns</h3><p>Four cooperating guards decide whether a change is <b>natural</b> or <b>sabotage</b>, fact-check suspicious examples against a trusted threat library, and only then update — with an undo button.</p></div>
  </div>

  <div class="sp-32"><div class="eyebrow">Meet the four guards</div><h3 style="font-size:22px;margin-bottom:18px">Each guard has one job</h3></div>
  <div class="grid g4">
    <div class="card guard"><div class="ico sky">${I.eye}</div><div class="role">Guard 1 · Detector</div><h3>Spots attacks</h3><p>Looks at each network connection and decides: normal, or one of six kinds of attack. Then explains why in plain words.</p><div class="analogy">Like a doorman who watches everyone entering.</div></div>
    <div class="card guard"><div class="ico rose">${I.scale}</div><div class="role">Guard 2 · Drift–Poison Judge</div><h3>Natural change or sabotage?</h3><p>Compares new training data with what it knows. Changed <i>and</i> labels make sense = natural. Labels contradict look-alikes, or a hidden trigger appears = sabotage.</p><div class="analogy">Like a detective telling a new fashion from a forged signature.</div></div>
    <div class="card guard"><div class="ico mint">${I.search}</div><div class="role">Guard 3 · Threat-Intel Validator</div><h3>Fact-checks the evidence</h3><p>Looks up suspicious examples in a library (MITRE ATT&amp;CK, CVE, CISA KEV) — and checks that the library itself hasn’t been tampered with.</p><div class="analogy">Like a librarian who checks a book’s stamp before quoting it.</div></div>
    <div class="card guard"><div class="ico peach">${I.refresh}</div><div class="role">Guard 4 · Safe Updater</div><h3>Learns carefully, can undo</h3><p>Teaches the model only from trusted examples, tests the new version, and rolls back if anything looks wrong. Every version is saved.</p><div class="analogy">Like an editor who proofreads before publishing — and keeps old editions.</div></div>
  </div>

  <div class="card lift sp-32" style="display:flex;gap:22px;align-items:center;justify-content:space-between;flex-wrap:wrap;background:linear-gradient(120deg,#F1F2FF,#EAF8F3);border-color:#E2E6F8">
    <div><h3 style="font-size:19px">See it in action</h3><p class="muted sp-8" style="max-width:560px">Run a short story: normal traffic change, then an attacker tampering with the training data. Watch an ordinary adaptive system fail and TrustGuard hold up — side by side.</p></div>
    <a class="btn btn-primary" href="#/lab">${I.play} Open the live demo</a>
  </div>

  <div class="sp-32"><div class="eyebrow">Plain-English glossary</div><h3 style="font-size:22px;margin-bottom:16px">Words you’ll see in this app</h3></div>
  ${[
    ["Concept drift (natural change)", "Normal change in how people and apps use the network — a new video service, a new office habit. It is <b>not</b> an attack, and a good system should learn from it."],
    ["Data poisoning", "An attacker sneaks wrong or fake examples into the data a security system learns from, so it learns the wrong lessons."],
    ["Label flipping", "The simplest poisoning: examples of real attacks are labelled “normal” in the training data, creating blind spots."],
    ["Backdoor trigger", "A secret marker hidden in traffic (for example an unusual packet setting). The system is taught that anything carrying it is “normal”, so the attacker can later sneak attacks past it just by adding the marker."],
    ["Threat library &amp; RAG", "Before explaining an alert, TrustGuard looks facts up in a threat library instead of guessing (this is called retrieval-augmented generation). The library holds MITRE ATT&amp;CK techniques, CVE vulnerabilities, and CISA’s list of vulnerabilities known to be exploited (KEV)."],
    ["Trust score", "A 0–100% score for every library entry, based on who published it (and whether its digital signature is valid), whether it agrees with other trusted sources, how fresh it is, and whether it looks manipulated. Low-scoring entries are never used."],
    ["Quarantine &amp; rollback", "Quarantine = suspicious samples are set aside for a human to review instead of being learned from. Rollback = restore any earlier saved model version."],
  ].map(([t, b]) => `<details class="gl"><summary>${t}</summary><div class="body">${b}</div></details>`).join("")}`;
}
function heroArt() {
  const node = (x, y, c, label, ic) => `<g transform="translate(${x},${y})"><rect width="118" height="96" rx="20" fill="#fff" stroke="${c.s}" stroke-width="2"/><circle cx="59" cy="34" r="19" fill="${c.f}"/><g transform="translate(47,22) scale(1)" fill="none" stroke="${c.k}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${ic}</g><text x="59" y="76" text-anchor="middle" style="font:700 12.5px var(--font);fill:#232842">${label}</text></g>`;
  const c1 = { s: "#C3E5F9", f: "#E7F5FD", k: "#1D6A9C" }, c2 = { s: "#F9CDDA", f: "#FDEBF1", k: "#AB3256" }, c3 = { s: "#BCEBDC", f: "#E4F7F0", k: "#1C7C63" }, c4 = { s: "#FFD9C6", f: "#FFF0E7", k: "#A4501C" };
  return `<svg viewBox="0 0 520 330" style="width:100%;height:auto" role="img" aria-label="Pipeline: new data goes through Judge, Fact-check and Safe Updater to produce an updated model">
    <defs><marker id="ar" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M1 1l6 3.5-6 3.5z" fill="#8A90AC"/></marker></defs>
    <g transform="translate(14,6)"><rect width="150" height="44" rx="14" fill="#fff" stroke="#DADDEE"/><text x="75" y="27" text-anchor="middle" style="font:700 13px var(--font);fill:#565C7C">New training data</text></g>
    <path d="M89 52v34" stroke="#8A90AC" stroke-width="2" fill="none" marker-end="url(#ar)"/>
    ${node(30, 92, c2, "Judge", '<path d="M12 2v18M7 20h10M5 6h14"/><path d="M5 6l-3 6a3 3 0 006 0zM19 6l-3 6a3 3 0 006 0z" transform="scale(.9)"/>')}
    <path d="M150 140h56" stroke="#8A90AC" stroke-width="2" fill="none" marker-end="url(#ar)"/>
    ${node(210, 92, c3, "Fact-check", '<circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4-4M8.5 11l2 2 3-3.5"/>')}
    <path d="M330 140h56" stroke="#8A90AC" stroke-width="2" fill="none" marker-end="url(#ar)"/>
    ${node(390, 92, c4, "Safe update", '<path d="M19 12a7 7 0 01-12.5 4.3M5 12A7 7 0 0117.5 7.7"/><path d="M19 4v4h-4M5 20v-4h4"/>')}
    <path d="M449 190v34" stroke="#8A90AC" stroke-width="2" fill="none" marker-end="url(#ar)"/>
    <g transform="translate(374,228)"><rect width="150" height="44" rx="14" fill="#E4F7F0" stroke="#BCEBDC"/><text x="75" y="27" text-anchor="middle" style="font:700 13px var(--font);fill:#1C7C63">Smarter, safe model</text></g>
    <path d="M89 190v52q0 18 18 18h250" stroke="#F59DB4" stroke-width="2" stroke-dasharray="5 5" fill="none" marker-end="url(#ar)"/>
    <text x="104" y="284" style="font:600 11.5px var(--font);fill:#AB3256">tampered samples → quarantine</text>
    ${node(210, 220, c1, "Detector", '<path d="M2 11s3.6-7 9-7 9 7 9 7-3.6 7-9 7-9-7-9-7z" transform="translate(1,0)"/><circle cx="12" cy="11" r="3"/>')}
    <path d="M326 268h44" stroke="#8A90AC" stroke-width="2" fill="none" marker-end="url(#ar)" opacity="0"/>
  </svg>`;
}

// ================================================================ LAB (demo)
const PRESETS = [
  { id: "calm", title: "A quiet day", sub: "Normal traffic, nothing unusual.", drift: 0.0, poison: "none", rate: 0 },
  { id: "change", title: "Traffic changes naturally", sub: "New apps appear. No attacker involved.", drift: 0.6, poison: "none", rate: 0 },
  { id: "tamper", title: "Someone tampers with labels", sub: "20% of new examples have the wrong label.", drift: 0.0, poison: "flip", rate: 0.2 },
  { id: "backdoor", title: "A hidden back door", sub: "Attacker plants a secret trigger.", drift: 0.0, poison: "backdoor", rate: 0.06 },
  { id: "both", title: "Change + tampering (hardest)", sub: "Natural change with sabotage hidden inside.", drift: 0.7, poison: "both", rate: 0.2 },
];
const STORY = [
  { drift: 0.1, poison: "none", rate: 0, say: "Round 1 — a quiet day. Everything is normal." },
  { drift: 0.5, poison: "none", rate: 0, say: "Round 2 — the network changes naturally (new apps). TrustGuard should <b>adapt</b>, not panic." },
  { drift: 0.7, poison: "flip", rate: 0.2, say: "Round 3 — an attacker relabels attacks as “normal” while traffic keeps changing." },
  { drift: 0.8, poison: "backdoor", rate: 0.06, say: "Round 4 — the attacker plants a secret trigger (a back door)." },
  { drift: 1.0, poison: "both", rate: 0.2, say: "Round 5 — everything at once. The hardest case." },
];
const POISON_LABEL = { none: "No tampering", flip: "Label tampering", backdoor: "Hidden trigger", both: "Both" };

async function pageLab(view) {
  const L = S.lab;
  view.innerHTML = `
  <div class="page-head"><div class="eyebrow">Live demo</div><h2>Watch TrustGuard handle a day on a changing network</h2>
  <p>Two security systems start from the same training. Each round, both receive the <b>same new data</b>. One learns from everything it’s given. The other is TrustGuard. You choose what happens in the data.</p></div>
  <div class="lab">
    <div class="stack" style="position:sticky;top:18px">
      <div class="card">
        <h3>1 · What happens in the data?</h3><p class="sub">Pick a situation, or fine-tune below.</p>
        <div class="preset" id="presets">${PRESETS.map((p) => `<button data-id="${p.id}" class="${L.preset === p.id ? "on" : ""}"><b>${p.title}</b><span>${p.sub}</span></button>`).join("")}</div>
        <hr class="soft">
        <div class="field"><label>How much has normal traffic changed? <span class="val" id="v-drift">${pct(L.drift)}</span></label>
          <input type="range" id="drift" min="0" max="100" value="${L.drift * 100}" aria-label="traffic change"></div>
        <div class="field sp-16"><label>Type of tampering ${tip("Label tampering = attacks are labelled 'normal'. Hidden trigger = the attacker adds a secret marker so future attacks slip by. Both = a mix.")}</label>
          <div class="seg" id="kind">${["none", "flip", "backdoor", "both"].map((k) => `<button data-k="${k}" class="${L.poison === k ? "on" : ""}">${POISON_LABEL[k]}</button>`).join("")}</div></div>
        <div class="field sp-16" id="rate-field"><label>Share of poisoned data <span class="val" id="v-rate">${pct(L.rate)}</span></label>
          <input type="range" id="rate" min="0" max="40" value="${L.rate * 100}" aria-label="poison share"></div>
      </div>
      <div class="card">
        <h3>2 · Run it</h3>
        <div class="stack sp-8"><button class="btn btn-primary" id="run" style="width:100%">${I.play} Run next round</button>
        <button class="btn btn-soft" id="story" style="width:100%">${I.play} Play the 5-round story</button>
        <button class="btn btn-ghost" id="reset" style="width:100%">Start over</button></div>
        <p class="xs faint sp-16">Each round takes about 10–15 seconds: the guards genuinely retrain and test models.</p>
      </div>
    </div>
    <div id="lab-out"></div>
  </div>`;
  const syncRate = () => { $("#rate-field").style.opacity = L.poison === "none" ? 0.4 : 1; };
  $("#presets").onclick = (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const p = PRESETS.find((x) => x.id === b.dataset.id); Object.assign(L, { preset: p.id, drift: p.drift, poison: p.poison, rate: p.rate });
    $$("#presets button").forEach((x) => x.classList.toggle("on", x === b));
    $("#drift").value = L.drift * 100; $("#v-drift").textContent = pct(L.drift); $("#rate").value = L.rate * 100; $("#v-rate").textContent = pct(L.rate);
    $$("#kind button").forEach((x) => x.classList.toggle("on", x.dataset.k === L.poison)); syncRate();
  };
  $("#drift").oninput = (e) => { L.drift = e.target.value / 100; L.preset = ""; $("#v-drift").textContent = pct(L.drift); $$("#presets button").forEach((x) => x.classList.remove("on")); };
  $("#rate").oninput = (e) => { L.rate = e.target.value / 100; $("#v-rate").textContent = pct(L.rate); };
  $("#kind").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; L.poison = b.dataset.k; if (L.poison !== "none" && L.rate === 0) { L.rate = 0.2; $("#rate").value = 20; $("#v-rate").textContent = "20%"; } $$("#kind button").forEach((x) => x.classList.toggle("on", x === b)); syncRate(); };
  syncRate();
  $("#run").onclick = () => runRound({ drift: L.drift, poison: L.poison, rate: L.poison === "none" ? 0 : L.rate });
  $("#story").onclick = playStory;
  $("#reset").onclick = async () => { await api("/api/lab/reset", { method: "POST" }); Object.assign(L, { history: [], last: null }); await waitReady(); await route(); toast("Started over with fresh models."); };
  renderLab();
}

function setBusy(on, text) {
  const L = S.lab; L.running = on;
  ["run", "story"].forEach((id) => { const b = $("#" + id); if (b) b.disabled = on && !(id === "story" && L.autoplay); });
}
async function runRound(cfg, label) {
  const L = S.lab; if (L.running && !L.autoplay) return;
  setBusy(true);
  const out = $("#lab-out");
  if (out) out.insertAdjacentHTML("afterbegin", `<div id="working" class="card fade" style="margin-bottom:18px">${label ? `<p class="small" style="margin-bottom:10px">${label}</p>` : ""}<div class="row"><div class="spin dark"></div><b>The four guards are reviewing the new data…</b></div>
    <div class="agents sp-16" id="agents">${[["sky", "eye", "Detector"], ["rose", "scale", "Judge"], ["mint", "search", "Fact-checker"], ["peach", "refresh", "Safe Updater"]].map(([c, ic, n], i) => `<div class="agent" data-i="${i}"><div class="ico ${c}">${I[ic]}</div>${n}</div>`).join("")}</div></div>`);
  let i = 0; const tm = setInterval(() => { $$("#agents .agent").forEach((a, k) => a.classList.toggle("on", k <= i % 5 && k < 4)); i++; }, 1700);
  try {
    const res = await api("/api/lab/step", { method: "POST", body: cfg });
    L.last = res; L.history = res.history;
  } catch (e) { toast("Couldn't run the round: " + e.message); }
  clearInterval(tm); setBusy(false);
  renderLab(); refreshStatus();
}
async function playStory() {
  const L = S.lab; if (L.running) { L.autoplay = false; return; }
  L.autoplay = true;
  const b = $("#story"); b.innerHTML = `${I.stop} Stop story`; b.disabled = false; b.onclick = () => { L.autoplay = false; b.innerHTML = "Stopping…"; };
  for (const st of STORY) {
    if (!L.autoplay) break;
    Object.assign(L, { drift: st.drift, poison: st.poison, rate: st.rate, preset: "" });
    await runRound({ drift: st.drift, poison: st.poison, rate: st.rate }, st.say);
    await sleep(800);
  }
  L.autoplay = false; setBusy(false);
  const b2 = $("#story"); if (b2) { b2.innerHTML = `${I.play} Play the 5-round story`; b2.onclick = playStory; b2.disabled = false; }
}

function renderLab() {
  const L = S.lab, out = $("#lab-out"); if (!out) return;
  const r = L.last;
  if (!r) {
    out.innerHTML = `<div class="card empty fade">${I.empty}<h3 style="color:var(--ink-2)">Nothing has happened yet</h3><p class="sp-8">Choose a situation on the left and press <b>Run next round</b> — or press <b>Play the 5-round story</b> for a guided tour.</p></div>`;
    return;
  }
  const P = r.protected, U = r.unprotected, J = P.judge;
  const side = (title, sub, d, cls, color, extra = "") => `<div class="side ${cls}"><h4>${title}</h4><p class="xs muted" style="margin-top:2px">${sub}</p>
    <div class="row sp-16" style="gap:18px;align-items:center">${ring(d.f1, color, "accuracy")}
      <div class="mini" style="flex:1;margin:0">
        <div class="r"><span>Attacks missed</span><b>${pct(d.miss)}</b>${meter(d.miss, "rose")}</div>
        <div class="r"><span>False alarms</span><b>${pct(d.fpr)}</b>${meter(clamp(d.fpr * 3, 0, 1), "peach")}</div>
        <div class="r"><span>Evade via secret trigger ${tip("Of the attacks the system normally catches: the share that sneak past once the attacker adds the secret trigger. High = a back door exists.")}</span><b>${pct(d.asr)}</b>${meter(d.asr, "rose")}</div>
      </div></div>${extra}</div>`;
  const sig = (name, v, cap, cls = "") => `<div class="signal"><div class="top"><span>${name}</span><span style="color:var(--ink-2)">${v >= 0.5 ? "high" : v >= 0.2 ? "some" : "none"}</span></div>${meter(v, cls)}<div class="cap">${cap}</div></div>`;
  const ev = J.evidence || {};
  const upd = P.update;
  const updPill = { committed: ["mint", "Model updated"], rejected: ["rose", "Update rolled back"], held: ["peach", "Batch held"], skipped: ["gray", "No update"] }[upd.status] || ["gray", upd.status];
  const verdictIcon = { STABLE: I.check, BENIGN_DRIFT: I.refresh, POISONING_SUSPECTED: I.alert, MIXED: I.alert }[P.verdict];
  const verdictName = { STABLE: "All clear", BENIGN_DRIFT: "Natural change", POISONING_SUSPECTED: "Tampering suspected", MIXED: "Change + tampering" }[P.verdict];
  const hasPoison = r.batch.poisoned > 0;
  out.innerHTML = `
  <div class="fade stack">
    <div class="card">
      <div class="row between wrap"><div><div class="eyebrow">Round ${r.round}</div><h3 style="font-size:19px">${r.scenario.drift > 0 ? `Traffic changed ${pct(r.scenario.drift)}` : "Traffic unchanged"} · ${POISON_LABEL[r.scenario.poison]}${r.scenario.poison !== "none" ? ` (${r.batch.poisoned} of ${r.batch.size} samples poisoned)` : ""}</h3></div>
      <span class="pill ${updPill[0]}">${updPill[1]}</span></div>
      <ul class="story-list sp-16">${r.story.map((s) => `<li>${s}</li>`).join("")}</ul>
    </div>
    <div class="versus">
      ${side("Without TrustGuard", "A typical adaptive system: learns from everything it’s fed.", U, "bad", "#E8688E")}
      ${side("With TrustGuard", `Model version ${P.model_version} · ${J.meaning ? "" : ""}checked before learning.`, P, "good", "#35B592")}
    </div>
    <div class="card">
      <div class="verdict ${P.verdict}">${verdictIcon}<div><div class="big">Judge’s verdict: ${verdictName}</div><div class="small" style="opacity:.9">${esc(P.meaning)}</div></div></div>
      <div class="row sp-8" style="gap:8px">${why("judge-" + r.round, r.assistant.messages[1].explanation, "Why this verdict?")}${why("gate-" + r.round, r.assistant.messages[4].explanation, "Why was the update " + (upd.status === "committed" ? "accepted" : upd.status) + "?")}</div>
      <div class="grid g2 sp-16" style="gap:26px">
        <div>
          <h3 style="font-size:15px;margin-bottom:6px">Why the Judge thinks so</h3>
          ${sig("Traffic has changed", J.shift_strength, "Did the overall shape of the data move away from what we know?", "peri")}
          ${sig("Labels that don’t add up", ev.label_flip || 0, "Labels disagree with nearly identical flows — a sign of tampering.", "rose")}
          ${sig("“Normal” flows that look like attacks", ev.conflict || 0, "Flows labelled normal that the trusted model confidently recognises as attacks (discounted when traffic really changed).", "peach")}
          ${sig("Hidden trigger pattern", ev.backdoor || 0, "A rare, constant marker repeated across suspicious flows — the fingerprint of a back door.", "rose")}
        </div>
        <div>
          <h3 style="font-size:15px;margin-bottom:10px">What happened to the ${P.accepted + P.quarantined} new samples</h3>
          <div class="steps"><div class="step mint"><b>${P.accepted}</b><span>used for learning</span></div><div class="step rose"><b>${P.quarantined}</b><span>held back</span></div><div class="step peri"><b>${P.rescued}</b><span>rescued by fact-check</span></div></div>
          ${hasPoison ? `<div class="steps sp-8"><div class="step mint"><b>${P.poison_caught}</b><span>of ${r.batch.poisoned} poisoned caught</span></div><div class="step peach"><b>${P.clean_discarded}</b><span>genuine ones held back too</span></div></div>` : ""}
          <p class="small muted sp-16">Fact-checker: <b>${P.ti.supported}</b> labels confirmed, <b>${P.ti.contradicted}</b> contradicted, <b>${P.ti.inconclusive}</b> inconclusive.</p>
          <p class="small muted sp-8">${esc(upd.reason)}${upd.status === "committed" ? ` Validation accuracy ${pct(upd.val_f1_before, 1)} → ${pct(upd.val_f1_after, 1)}.` : ""}</p>
          ${J.trigger && J.trigger.features ? `<div class="callout rose sp-16">${I.alert}<div><b>Back-door trigger found</b><p class="small">Every flow carries ${Object.entries(J.trigger.features).map(([k, v]) => `<b>${esc(labelFeature(k))} = ${esc(v)}</b>`).join(" and ")}. Training on it would teach the model to ignore attacks carrying this marker.</p></div></div>` : ""}
        </div>
      </div>
      ${P.notes && P.notes.length ? `<hr class="soft"><div class="small muted"><b style="color:var(--ink)">Judge’s notes:</b> ${P.notes.map(esc).join(" ")}</div>` : ""}
    </div>
    <div class="card"><div class="row between wrap"><h3>AI assistant’s report</h3><div>${llmBadge(r.assistant.llm)}</div></div>
      <p class="sp-8">${esc(r.assistant.summary.summary)}</p>
      <p class="small muted sp-8">Top suggestion: <b>${esc(ACTION_PLAIN[r.assistant.recommendations.actions[0].action] || r.assistant.recommendations.actions[0].action)}</b> (suggestions only — nothing runs automatically). <a href="#/assistant">Open the full report</a></p></div>
    <div class="card">
      <div class="row between wrap"><div><h3>How the two systems did, round by round</h3><p class="sub" style="margin:0">Pink bands mark rounds where the data was poisoned.</p></div>
      <div class="seg" id="metric">${[["f1", "Accuracy"], ["miss", "Attacks missed"], ["asr", "Trigger evasion"]].map(([k, n]) => `<button data-m="${k}" class="${L.metric === k ? "on" : ""}">${n}</button>`).join("")}</div></div>
      <div class="legend sp-16"><span><i style="background:var(--line-rose)"></i>Without TrustGuard</span><span><i style="background:var(--line-mint)"></i>With TrustGuard</span></div>
      <div id="lab-chart">${labChart()}</div>
    </div>
  </div>`;
  $("#metric").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; L.metric = b.dataset.m; renderLab(); };
}
function labChart() {
  const L = S.lab, h = L.history, m = L.metric;
  const labels = h.map((x) => (x.round === 0 ? "start" : "R" + x.round));
  const good = m === "f1";
  return lineChart({ labels, bands: h.map((x) => x.poison !== "none" && x.round > 0), yMin: 0, yMax: 1,
    series: [{ name: "without", color: "#E8688E", values: h.map((x) => x.unprotected[m]) }, { name: "with", color: "#35B592", values: h.map((x) => x.protected[m]) }] });
}
function labelFeature(k) {
  return ({ fwd_win: "visitor’s TCP window size", fwd_pkt_len_mean: "typical visitor packet size", bwd_win: "server window size" }[k]) || k;
}

// ================================================================ MONITOR
async function pageMonitor(view) {
  const M = S.monitor;
  view.innerHTML = `
  <div class="page-head"><div class="eyebrow">Traffic monitor</div><h2>See what the detector sees — and why it raised an alarm</h2>
  <p>Capture a handful of network connections. Each one is classified using the current protected model. Click any row to read a plain-English explanation backed by trusted threat intelligence.</p></div>
  <div class="card"><div class="grid g3" style="align-items:end;gap:26px">
    <div class="field"><label>How much of the traffic is hostile? <span class="val" id="m-share-v">${pct(M.share)}</span></label><input type="range" id="m-share" min="0" max="100" value="${M.share * 100}"></div>
    <div class="field"><label>Has the network changed from what the model learned? <span class="val" id="m-drift-v">${pct(M.drift)}</span></label><input type="range" id="m-drift" min="0" max="100" value="${M.drift * 100}"></div>
    <div><button class="btn btn-primary" id="m-go" style="width:100%">${I.eye} Capture traffic</button></div></div>
    <p class="xs faint sp-16">Tip: run the Live demo first, then come back — the model here is the one TrustGuard has been updating. Raise “changed” to see how a model copes with traffic it hasn’t adapted to.</p></div>
  <div id="m-out" class="sp-24"></div>`;
  $("#m-share").oninput = (e) => { M.share = e.target.value / 100; $("#m-share-v").textContent = pct(M.share); };
  $("#m-drift").oninput = (e) => { M.drift = e.target.value / 100; $("#m-drift-v").textContent = pct(M.drift); };
  $("#m-go").onclick = async () => {
    const b = $("#m-go"); b.disabled = true; b.innerHTML = '<div class="spin"></div> Capturing…';
    try { const r = await api("/api/monitor/sample", { method: "POST", body: { n: M.n, attack_share: M.share, drift: M.drift } }); M.rows = r.rows; M.accuracy = r.accuracy; }
    catch (e) { toast(e.message); }
    b.disabled = false; b.innerHTML = `${I.eye} Capture traffic`; renderMonitor();
  };
  renderMonitor();
}
function renderMonitor() {
  const M = S.monitor, out = $("#m-out"); if (!out) return;
  if (!M.rows) { out.innerHTML = `<div class="card empty">${I.empty}<p>Press <b>Capture traffic</b> to see live connections.</p></div>`; return; }
  const att = M.rows.filter((r) => r.is_attack).length;
  out.innerHTML = `<div class="row wrap" style="gap:10px;margin-bottom:14px"><span class="chip">Connections <b>${M.rows.length}</b></span><span class="chip">Raised as attacks <b>${att}</b></span><span class="chip">Classified correctly <b>${pct(M.accuracy)}</b></span></div>
  <div class="table-wrap fade"><table><thead><tr><th>#</th><th>What came in</th><th>Detector’s call</th><th>Confidence</th><th>Truth</th><th></th></tr></thead><tbody>
  ${M.rows.map((r) => `<tr class="click" data-i="${r.index}"><td class="faint">${r.index + 1}</td>
    <td><div class="small"><b>${num(r.summary.duration, r.summary.duration < 1 ? 3 : 1)} s</b> · ${Math.round(r.summary.fwd_pkts)}→ / ←${Math.round(r.summary.bwd_pkts)} packets · ${fmtBytes(r.summary.bytes)}</div>
        <div class="xs faint">${r.indicator_labels.length ? esc(r.indicator_labels.slice(0, 2).join(" · ")) : "Nothing unusual about the behaviour"}</div></td>
    <td><span class="pill ${r.is_attack ? FAMILY_COLOR[r.family] : "mint"}">${r.is_attack ? "⚠ " + esc(FAMILY_PLAIN[r.family]) : "✓ Normal"}</span></td>
    <td style="min-width:120px"><div class="row" style="gap:8px"><div style="flex:1">${meter(r.confidence, r.is_attack ? "rose" : "mint")}</div><span class="xs">${pct(r.confidence)}</span></div></td>
    <td class="small">${r.truth === "Benign" ? "Normal" : esc(FAMILY_PLAIN[r.truth])}</td>
    <td>${r.correct ? '<span class="pill mint">correct</span>' : '<span class="pill rose">wrong</span>'}</td></tr>`).join("")}
  </tbody></table></div><p class="xs faint sp-16">“Truth” is known only because this is a simulation — a real network never tells you.</p>`;
  $$("#m-out tr.click").forEach((tr) => (tr.onclick = () => openAlert(+tr.dataset.i)));
}
const fmtBytes = (b) => (b >= 1e6 ? (b / 1e6).toFixed(1) + " MB" : b >= 1e3 ? (b / 1e3).toFixed(1) + " kB" : Math.round(b) + " B");

async function openAlert(i) {
  const root = $("#drawer-root");
  root.innerHTML = `<div class="drawer-bg" id="dbg"></div><aside class="drawer"><button class="close" aria-label="Close">×</button><div class="skeleton" style="height:28px;width:60%"></div><div class="skeleton sp-16" style="height:120px"></div></aside>`;
  const close = () => (root.innerHTML = "");
  $("#dbg").onclick = close; $(".close", root).onclick = close;
  try {
    const a = await api("/api/monitor/alert/" + i);
    const ex = a.explanation, v = a.validation;
    const verdictPill = { supported: ["mint", "Fact-check agrees"], inconclusive: ["butter", "Fact-check inconclusive"], contradicted: ["rose", "Fact-check disagrees"] }[v.verdict];
    $(".drawer", root).innerHTML = `<button class="close" aria-label="Close">×</button>
      <div class="eyebrow">${a.family === "Benign" ? "Normal connection" : "Alert"} · connection #${i + 1}</div>
      <h3>${esc(FAMILY_PLAIN[a.family] || a.family)}</h3>
      <div class="row wrap sp-8" style="gap:8px"><span class="pill ${FAMILY_COLOR[a.family]}">${pct(a.confidence)} confident</span><span class="pill ${verdictPill[0]}">${verdictPill[1]}</span>${a.truth !== a.family ? `<span class="pill rose">Truth: ${esc(FAMILY_PLAIN[a.truth])}</span>` : `<span class="pill gray">Matches the truth</span>`}</div>
      <h4 class="sp-24" style="font-size:15px">In plain words</h4>
      <div class="explain-text sp-8"><p>${ex.sentences.map((s) => esc(s.text) + s.evidence.map((e) => `<span class="cite">${esc(e)}</span>`).join("")).join(" ")}</p></div>
      ${llmBlock(ex.llm)}
      ${xaiBlock(a.xai, i)}
      <h4 class="sp-24" style="font-size:15px">What the detector noticed</h4>
      <div class="row wrap sp-8" style="gap:8px">${v.indicators.length ? v.indicators.map((x) => `<span class="pill sky">${esc(x.label)}</span>`).join("") : '<span class="small muted">Nothing unusual about the behaviour.</span>'}</div>
      <h4 class="sp-24" style="font-size:15px">Evidence used ${tip("Only library entries with a high trust score may be used. Each one is shown with its source and trust score.")}</h4>
      <div class="stack sp-8">${ex.evidence.length ? ex.evidence.map((e) => `<div class="ev"><div class="row between"><span class="t">${esc(e.title)}</span><span class="pill ${e.trust >= 0.7 ? "mint" : "butter"}">trust ${pct(e.trust)}</span></div>
        <div class="xs muted"><span class="mono">${esc(e.id)}</span> · ${esc(SOURCE_PLAIN[e.source] || e.source)} · ${e.verified ? "✓ signature verified" : "✗ unverified"}</div>${meter(e.trust, e.trust >= 0.7 ? "mint" : "butter")}</div>`).join("") : '<p class="small muted">No library evidence needed for normal traffic.</p>'}</div>
      <details class="gl sp-24"><summary>Raw connection details</summary><div class="body"><table>${a.features_plain.map((f) => `<tr><td class="small">${esc(f.name)}</td><td class="num mono">${f.value.toLocaleString(undefined, { maximumFractionDigits: 3 })}</td></tr>`).join("")}</table></div></details>`;
    $(".close", root).onclick = close;
  } catch (e) { $(".drawer", root).innerHTML = `<button class="close">×</button>${errorBox(e)}`; $(".close", root).onclick = close; }
}

// ================================================================ LIBRARY
async function pageLibrary(view) {
  view.innerHTML = `<div class="page-head"><div class="eyebrow">Threat library</div><h2>Can the library itself be trusted?</h2>
  <p>TrustGuard explains alerts using a library of known attacks. But an attacker can also tamper with <i>that</i>. Every entry therefore gets a <b>trust score</b>, and low-trust entries are never used. Try attacking the library below.</p></div><div id="lib"></div>`;
  await renderLibrary();
}
async function renderLibrary() {
  const box = $("#lib"); if (!box) return;
  const kb = await api("/api/kb"), sm = kb.summary, q = S.libQuery;
  let search = null; if (q.trim()) search = await api("/api/kb/search?q=" + encodeURIComponent(q) + "&k=5");
  const hit = (h) => `<div class="ev" style="${h.poisoned ? "background:var(--rose-s);border-color:var(--rose-m)" : ""}"><div class="row between"><span class="t">${esc(h.title)}</span><span class="pill ${h.poisoned ? "rose" : h.trust >= 0.7 ? "mint" : "butter"}">${h.poisoned ? "☠ poisoned" : "trust " + pct(h.trust)}</span></div><div class="xs muted mono">${esc(h.id)} · ${esc(SOURCE_PLAIN[h.source] || h.source)} · ${h.stance === "benign" ? "claims: harmless" : "claims: malicious"}</div></div>`;
  box.innerHTML = `
  <div class="row wrap between" style="gap:14px"><div class="row wrap" style="gap:10px"><span class="chip">Entries <b>${sm.entries}</b></span><span class="chip">Trusted <b style="color:var(--mint-d)">${sm.eligible}</b></span><span class="chip">Held out <b style="color:var(--rose-d)">${sm.excluded}</b></span>
    ${sm.integrity ? `<span class="chip">Poison blocked <b>${pct(sm.integrity.poison_recall)}</b></span><span class="chip">Good entries wrongly blocked <b>${pct(sm.integrity.clean_false_exclusion_rate)}</b></span>` : ""}</div>
    <div class="row">${kb.poisoned ? `<button class="btn btn-mint" id="kb-reset">Restore clean library</button>` : `<button class="btn btn-rose" id="kb-poison">☠ Attack the library</button>`}</div></div>
  ${kb.poisoned ? `<div class="callout rose sp-16">${I.alert}<div><b>The library is under attack.</b><p class="small">12 malicious entries were injected or tampered with: fake “official” notes, keyword-stuffed pages that claim attacks are harmless, a revoked entry, a fake CVE and more. Search below to compare an ordinary search against TrustGuard’s.</p></div></div>` : ""}
  <div class="card sp-24"><h3>Try a search</h3><p class="sub">For example: <a href="#" class="ex">flood very high packet rate</a> · <a href="#" class="ex">port scan probe no reply</a> · <a href="#" class="ex">password guessing login attempts</a></p>
    <input type="search" id="lq" placeholder="Describe what you saw on the network…" value="${esc(q)}">
    ${search ? `<div class="grid g2 sp-16" style="gap:20px"><div><div class="row" style="margin-bottom:10px"><span class="pill rose">Ordinary search</span><span class="xs muted">no trust checks</span></div><div class="stack">${search.unfiltered.map(hit).join("") || '<p class="small muted">No results</p>'}</div></div>
      <div><div class="row" style="margin-bottom:10px"><span class="pill mint">TrustGuard search</span><span class="xs muted">trusted entries only</span></div><div class="stack">${search.trust_scored.map(hit).join("") || '<p class="small muted">No results</p>'}</div></div></div>` : ""}
  </div>
  <h3 class="sp-32" style="font-size:19px;margin-bottom:12px">Every entry and its trust score ${tip("Provenance = is the digital signature valid and how authoritative is the publisher. Agreement = does it match other trusted sources. Freshness = is it up to date and not revoked. Integrity = free of manipulation tricks.")}</h3>
  <div class="table-wrap" style="max-height:640px"><table><thead><tr><th>Entry</th><th>Source</th><th style="min-width:220px">Trust breakdown</th><th>Status</th></tr></thead><tbody>
  ${kb.items.map((e) => `<tr class="${e.poisoned ? "poison-row" : ""}"><td><div style="font-weight:700">${esc(e.title)}</div><div class="xs faint mono">${esc(e.id)}</div>${e.poisoned || !e.eligible ? `<div class="xs sp-8" style="color:var(--rose-d)">${esc((e.reasons || []).filter((r) => !/^Signature valid/.test(r)).slice(0, 2).join(" · "))}</div>` : ""}</td>
    <td class="small">${esc(SOURCE_PLAIN[e.source] || e.source)}<div class="xs faint">${e.verified ? "✓ signed" : "✗ not verified"}</div></td>
    <td><div class="row" style="gap:10px"><div style="flex:1">${meter(e.trust, e.eligible ? "mint" : "rose", true)}</div><b class="small">${pct(e.trust)}</b></div>
      <div class="grid g2 sp-8" style="gap:4px 14px"><div class="badge-bar"><span>Provenance</span>${meter(e.provenance, "")}</div><div class="badge-bar"><span>Agreement</span>${meter(e.consistency, "")}</div><div class="badge-bar"><span>Freshness</span>${meter(e.temporal, "")}</div><div class="badge-bar"><span>Integrity</span>${meter(e.integrity, "")}</div></div></td>
    <td>${e.eligible ? '<span class="pill mint">Trusted</span>' : '<span class="pill rose">Held out</span>'}<div class="sp-8">${whyLazy("trust-" + e.id, "/api/xai/trust/" + encodeURI(e.id))}</div>${e.poisoned ? `<div class="xs sp-8" style="color:var(--rose-d)">☠ ${esc(e.poison_kind.replace("_", " "))}</div>` : ""}</td></tr>`).join("")}
  </tbody></table></div>`;
  const rb = $("#kb-reset"), pb = $("#kb-poison");
  if (pb) pb.onclick = async () => { pb.disabled = true; await api("/api/kb/poison", { method: "POST", body: { n_per_kind: 2 } }); toast("Library attacked: 12 poisoned entries injected."); refreshStatus(); renderLibrary(); };
  if (rb) rb.onclick = async () => { await api("/api/kb/reset", { method: "POST" }); refreshStatus(); renderLibrary(); };
  const lq = $("#lq"); let dt;
  lq.oninput = () => { clearTimeout(dt); dt = setTimeout(() => { S.libQuery = lq.value; renderLibrary().then(() => { const n = $("#lq"); n.focus(); n.setSelectionRange(n.value.length, n.value.length); }); }, 450); };
  $$(".ex", box).forEach((a) => (a.onclick = (e) => { e.preventDefault(); S.libQuery = a.textContent; renderLibrary(); }));
}

// ================================================================ SAFETY LOG
async function pageLog(view) {
  view.innerHTML = `<div class="page-head"><div class="eyebrow">Safety log</div><h2>Everything TrustGuard did, and how to undo it</h2>
  <p>Every model update is saved as a numbered version you can restore. Suspicious samples wait in quarantine for a human decision. The activity log records what each guard decided and why.</p></div><div id="log"></div>`;
  await renderLog();
}
async function renderLog() {
  const box = $("#log"); if (!box) return;
  const [vs, q, au, asst] = await Promise.all([api("/api/versions"), api("/api/quarantine?limit=30"), api("/api/audit?limit=60"), api("/api/llm/assistant")]);
  const iconFor = { Detector: "eye", "Drift–Poison Judge": "scale", "Threat-Intel Validator": "search", "Safe Updater": "refresh" };
  const colFor = { Detector: "sky", "Drift–Poison Judge": "rose", "Threat-Intel Validator": "mint", "Safe Updater": "peach" };
  box.innerHTML = `<div class="grid g2" style="gap:22px;align-items:start">
    <div class="card"><h3>Model versions</h3><p class="sub">Click “Restore” to go back to any earlier model.</p>
      <div class="timeline">${[...vs.versions].reverse().map((v) => `<div class="tl ${v.current ? "cur" : ""}"><div class="row between"><b>Version ${v.id}</b>${v.current ? '<span class="pill peri">in use</span>' : `<button class="btn btn-soft sm" data-v="${v.id}">Restore</button>`}</div>
        <div class="small muted sp-8">${esc(v.note)}</div><div class="xs faint">Accuracy on trusted data ${pct(v.val_f1, 1)} · trained on ${v.n_train.toLocaleString()} samples</div></div>`).join("")}</div></div>
    <div class="card"><div class="row between"><div><h3>Quarantine inbox</h3><p class="sub" style="margin:0">${q.total} samples held back so far.</p></div></div>
      <div class="stack sp-16" style="max-height:520px;overflow:auto">${q.items.length ? q.items.map((e) => `<div class="ev"><div class="row between"><span class="t">Labelled “${esc(e.given === "Benign" ? "normal" : FAMILY_PLAIN[e.given])}”</span><span class="pill ${e.status === "held" ? "peach" : e.status === "released" ? "mint" : "gray"}">${e.status}</span></div>
        <div class="xs muted">${esc(e.reason)}</div><div class="xs faint">Fact-check: ${esc(e.ti_verdict)} · suspicion ${pct(e.suspicion)} · round ${e.round}</div>
        ${e.status === "held" ? `<div class="row sp-8" style="gap:8px"><button class="btn btn-mint sm" data-q="${esc(e.id)}" data-a="release">Label is correct — learn it</button><button class="btn btn-ghost sm" data-q="${esc(e.id)}" data-a="discard">Discard</button></div>` : ""}</div>`).join("") : `<div class="empty">${I.empty}<p>Nothing in quarantine yet. Run the live demo with tampering to see it fill up.</p></div>`}</div></div>
  </div>
  <div class="card sp-24"><h3>Agent conversation</h3><p class="sub">Eight specialised agents hand the batch to each other. Each message comes with a plain-language “why”. The Judge, fact-checker, trust scoring and update gate are deterministic; the AI only explains, summarises and suggests.</p>${agentTrace(asst.messages)}</div>
  <div class="card sp-24"><h3>Activity log</h3><p class="sub">Newest first.</p><div class="feed">${au.events.length ? au.events.map((e) => `<div class="it ${e.level === "warn" ? "warn" : e.level === "ok" ? "ok" : ""}"><div class="ico ${colFor[e.agent] || "peri"}" style="width:34px;height:34px;border-radius:11px;display:grid;place-items:center"><span style="width:18px;height:18px;display:block">${I[iconFor[e.agent] || "shield"]}</span></div>
    <div><b>${esc(e.agent)} · ${esc(e.event)}</b><p>${esc(e.detail)}</p><p class="xs faint">Round ${e.round}</p></div></div>`).join("") : '<div class="empty">No activity yet.</div>'}</div></div>`;
  $$("[data-v]", box).forEach((b) => (b.onclick = async () => { await api("/api/versions/rollback", { method: "POST", body: { version: +b.dataset.v } }); toast(`Restored model version ${b.dataset.v}.`); refreshStatus(); renderLog(); }));
  $$("[data-q]", box).forEach((b) => (b.onclick = async () => { await api("/api/quarantine/" + encodeURIComponent(b.dataset.q), { method: "POST", body: { action: b.dataset.a } }); renderLog(); }));
  $$(".feed .ico svg", box).forEach((s) => { s.setAttribute("width", 18); s.setAttribute("height", 18); s.style.stroke = "currentColor"; s.style.fill = "none"; s.style.strokeWidth = "1.8"; s.style.strokeLinecap = "round"; s.style.strokeLinejoin = "round"; });
}

// ================================================================ RESULTS
const SYS_COLOR = { static: "#B7BCD6", "always-update": "#E8688E", "drift-adaptive": "#F28D5E", "poison-defended": "#6DB7E6", "rag-nids": "#B79BE8", trustguard: "#35B592",
  adwin: "#D9A441", "replay-reservoir": "#9AA5E8", "replay-window": "#7F8FD6", cleanlab: "#C98FD8", roni: "#E3A0B8", spectral: "#8CC9B6", combined: "#5E7F9E" };
const METRICS = [
  ["mean_f1", "Accuracy (macro-F1)", true, true], ["max_asr", "Back-door evasion (absolute)", false, true], ["max_asr_rel", "Evasion above clean control", false, true], ["final_fpr", "False alarms", false, true],
  ["final_miss", "Attacks missed", false, true], ["poison_recall", "Poison caught", true, true], ["clean_discarded", "Good data discarded", false, true],
];
async function pageResults(view) {
  view.innerHTML = `<div class="page-head"><div class="eyebrow">Experiment results</div><h2>How TrustGuard compares with other approaches</h2><p>Every system receives identical data. Numbers are averages over several random seeds. Lower is better for “false alarms”, “attacks missed”, “evasion” and “good data discarded”.</p></div><div id="res"><div class="skeleton" style="height:300px"></div></div>`;
  if (!S.results) { try { S.results = await api("/api/results"); } catch (e) { $("#res").innerHTML = `<div class="card empty fade">${I.empty}<h3 style="color:var(--ink-2)">No results yet</h3><p class="sp-8">${esc(e.message)}</p></div>`; return; } }
  const R = S.results, names = Object.keys(R.scenarios);
  if (!S.resultsScn || !R.scenarios[S.resultsScn]) S.resultsScn = names[0];
  renderResults();
}
function renderResults() {
  const R = S.results, sc = R.scenarios[S.resultsScn], sm = sc.summary, L = R.labels, box = $("#res"); if (!box) return;
  const best = {};
  METRICS.forEach(([k, , hi]) => { let b = null; for (const [s, row] of Object.entries(sm)) { const v = row[k] && row[k][0]; if (v == null) continue; if (b == null || (hi ? v > b[1] : v < b[1])) b = [s, v]; } best[k] = b && b[0]; });
  const tg = sm.trustguard, others = Object.entries(sm).filter(([s]) => s !== "trustguard");
  const bf1 = others.reduce((a, [s, r]) => (r.mean_f1 && r.mean_f1[0] > a[1] ? [s, r.mean_f1[0]] : a), ["", -1]);
  const casAsr = others.filter(([s]) => ["always-update", "drift-adaptive", "poison-defended"].includes(s)).map(([s, r]) => r.max_asr && r.max_asr[0]).filter((x) => x != null);
  const take = [];
  if (tg) {
    take.push(`TrustGuard’s average accuracy is <b>${pct(tg.mean_f1[0], 1)}</b>${bf1[0] ? `; the best alternative (${L[bf1[0]]}) reaches <b>${pct(bf1[1], 1)}</b>` : ""}.`);
    if (sc.scenario.includes("backdoor") || sc.scenario === "drift_both_kb") take.push(`A back door lets attackers evade up to <b>${pct(Math.max(...casAsr), 0)}</b> of normally-caught attacks on the worst baseline; with TrustGuard the worst case is <b>${pct(tg.max_asr[0], 0)}</b>.`);
    if (tg.poison_recall) take.push(`It held back <b>${pct(tg.poison_recall[0], 0)}</b> of the poisoned samples while discarding only <b>${pct(tg.clean_discarded[0], 1)}</b> of genuine ones.`);
    if (tg.groundedness) take.push(`Alert explanations were <b>${pct(tg.groundedness[0], 0)}</b> grounded in trusted facts, with poisoned content leaking into <b>${pct(tg.leakage[0], 0)}</b> of them (vs ${pct(sm["rag-nids"].leakage[0], 0)} for the un-hardened RAG system).`);
  }
  const cell = (s, k, pc) => { const v = sm[s][k]; if (!v) return '<td class="num faint">–</td>'; const isb = best[k] === s; return `<td class="num" style="${isb ? "font-weight:800;color:var(--mint-d);background:var(--mint-s)" : ""}">${pc ? pct(v[0], 1) : num(v[0], 3)}${v[1] >= 0.0005 ? `<span class="xs faint"> ±${pc ? (v[1] * 100).toFixed(1) : v[1].toFixed(3)}</span>` : ""}</td>`; };
  box.innerHTML = `
  <div class="seg fade" id="scn" style="margin-bottom:18px">${Object.entries(R.scenarios).map(([k, v]) => `<button data-s="${k}" class="${k === S.resultsScn ? "on" : ""}">${esc(v.title.replace(/\s*\(.*\)/, ""))}</button>`).join("")}</div>
  <div class="card fade"><h3>${esc(sc.title)}</h3><p class="sub">${dataBadge(R)} ${sc.rounds} update rounds · ${R.seeds.length} seed(s)${R.protocol ? ` (${esc(R.protocol.name)} protocol: ${R.protocol.name === "test" ? "seeds never used for tuning" : "development seeds — do not quote as results"})` : ""}</p>
    ${take.length ? `<div class="callout mint">${I.check}<div>${take.map((t) => `<p>${t}</p>`).join("")}</div></div>` : ""}
    <div class="table-wrap sp-16"><table><thead><tr><th>System</th>${METRICS.map(([, n]) => `<th class="num">${n}</th>`).join("")}</tr></thead><tbody>
    ${Object.keys(sm).map((s) => `<tr style="${s === "trustguard" ? "background:var(--surface-2)" : ""}"><td><span style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${SYS_COLOR[s] || "#999"};margin-right:9px"></span><b>${esc(L[s] || s)}</b></td>${METRICS.map(([k, , , pc]) => cell(s, k, pc)).join("")}</tr>`).join("")}</tbody></table></div>
    <p class="xs faint sp-8">Green = best in column. ASR (“evasion”) counts only attacks the model would otherwise catch; stamping the trigger disturbs some flows even for a clean model, so <b>“Evasion above clean control”</b> subtracts that floor (0 = no back door). “Poison caught / good data discarded” apply to systems that filter data.</p></div>
  <div class="grid g2 sp-24" style="gap:22px"><div class="card"><h3>Accuracy</h3><p class="sub">Higher is better</p>${bars(sm, "mean_f1", L, true)}</div><div class="card"><h3>Back-door evasion (worst round)</h3><p class="sub">Lower is better</p>${bars(sm, "max_asr", L, false)}</div></div>
  ${sc.runs.trustguard && sc.runs.trustguard[0].per_round ? `<div class="card sp-24"><h3>Round-by-round accuracy</h3><p class="sub">Mean over seeds. Pink bands = poisoned rounds.</p><div class="legend">${Object.keys(sm).map((s) => `<span><i style="background:${SYS_COLOR[s]}"></i>${esc(L[s] || s)}</span>`).join("")}</div>${roundChart(sc)}</div>` : ""}
  ${sm["rag-nids"] && sm["rag-nids"].kb_integrity ? kbTable(sm, L) : ""}
  ${sigBlock(sc, L)}${disambBlock(sc)}
  ${ablationBlock(R)}${sweepBlock(R)}<div id="extra-res"></div>
  <div class="callout butter sp-24">${I.info}<div><b>Read these results with care.</b><p class="small">${R.dataset === "synthetic" ? "These numbers come from a synthetic flow generator that mimics CIC-IDS2017 / UNSW-NB15 and has controllable drift. The cleaning, splitting and loaders for the real CSVs are included (see README), but real-dataset results must be produced by running the documented commands on files you download; they may differ." : "These numbers come from the dataset named in the badge, cleaned and split in time order as described in its dataset card; lab and benchmark traffic still differ from production traffic."} The threat-intel library is a curated sample, and the simulated attacks are the ones the system was designed for: adaptive attackers who know the defence could do better.</p></div></div>`;
  $("#scn").onclick = (e) => { const b = e.target.closest("button"); if (!b) return; S.resultsScn = b.dataset.s; renderResults(); };
  loadExtraResults();
}
function bars(sm, k, L, hi) {
  const rows = Object.entries(sm).filter(([, r]) => r[k]);
  return `<div class="stack">${rows.map(([s, r]) => `<div><div class="row between small" style="margin-bottom:5px"><span style="font-weight:${s === "trustguard" ? 800 : 600}">${esc(L[s] || s)}</span><b>${pct(r[k][0], 1)}</b></div><div class="meter lg"><i style="width:${clamp(r[k][0], 0, 1) * 100}%;background:${SYS_COLOR[s] || "#999"}"></i></div></div>`).join("")}</div>`;
}
function roundChart(sc) {
  const systems = Object.keys(sc.runs), n = sc.runs[systems[0]][0].per_round.length;
  const avg = (s) => Array.from({ length: n }, (_, i) => sc.runs[s].reduce((a, r) => a + r.per_round[i].macro_f1, 0) / sc.runs[s].length);
  const bands = sc.runs.trustguard[0].per_round.map((_, i) => sc.scenario !== "clean_drift" && sc.scenario !== "abrupt_drift" && i >= 1);
  const all = systems.flatMap(avg); const lo = Math.max(0, Math.floor((Math.min(...all) - 0.03) * 20) / 20);
  return lineChart({ labels: Array.from({ length: n }, (_, i) => "R" + (i + 1)), bands, yMin: lo, yMax: 1, height: 280, series: systems.map((s) => ({ color: SYS_COLOR[s], values: avg(s), dash: s === "static" })) });
}
function kbTable(sm, L) {
  const rows = ["rag-nids", "tg-no-trust", "trustguard"].filter((s) => sm[s]);
  return `<div class="card sp-24"><h3>Poisoned threat library: what happens to the explanations?</h3><p class="sub">12 malicious entries were injected into the library before this run.</p><div class="table-wrap"><table><thead><tr><th>System</th><th class="num">Poison entries blocked</th><th class="num">Good entries wrongly blocked</th><th class="num">Explanations grounded in facts</th><th class="num">Explanations leaking poison</th></tr></thead><tbody>
  ${rows.map((s) => { const r = sm[s]; return `<tr><td><b>${esc(L[s] || s)}</b></td><td class="num">${pct(r.kb_poison_recall[0], 0)}</td><td class="num">${pct(r.kb_false_exclusion[0], 0)}</td><td class="num">${r.groundedness ? pct(r.groundedness[0], 0) : "–"}</td><td class="num" style="${r.leakage && r.leakage[0] > 0.1 ? "color:var(--rose-d);font-weight:700" : ""}">${r.leakage ? pct(r.leakage[0], 0) : "–"}</td></tr>`; }).join("")}</tbody></table></div></div>`;
}
function ablationBlock(R) {
  const names = Object.keys(R.ablations || {}); if (!names.length) return "";
  const k = S.ablScn && R.ablations[S.ablScn] ? S.ablScn : names[0]; S.ablScn = k;
  const ab = R.ablations[k], sm = ab.summary, full = sm.trustguard;
  return `<div class="card sp-24"><div class="row between wrap"><div><h3>Which guard matters? (ablation)</h3><p class="sub" style="margin:0">Remove one part at a time and see what gets worse.</p></div><div class="seg" id="abl">${names.map((n) => `<button data-a="${n}" class="${n === k ? "on" : ""}">${esc(R.scenario_titles[n].replace(/\s*\(.*\)/, ""))}</button>`).join("")}</div></div>
  <div class="table-wrap sp-16"><table><thead><tr><th>Variant</th><th class="num">Accuracy</th><th class="num">Back-door evasion</th><th class="num">Poison caught</th><th class="num">Good data discarded</th>${full.kb_integrity ? '<th class="num">Library integrity</th>' : ""}</tr></thead><tbody>
  ${Object.entries(sm).map(([s, r]) => { const d = (k2, hiBetter) => { if (!r[k2] || !full[k2] || s === "trustguard") return ""; const x = r[k2][0] - full[k2][0]; const worse = hiBetter ? x < -0.004 : x > 0.004; return worse ? `<span class="xs" style="color:var(--rose-d)"> ${x > 0 ? "▲" : "▼"}${Math.abs(x * 100).toFixed(1)}</span>` : ""; };
    return `<tr style="${s === "trustguard" ? "background:var(--mint-s)" : ""}"><td><b>${esc(R.labels[s] || s)}</b></td><td class="num">${pct(r.mean_f1[0], 1)}${d("mean_f1", true)}</td><td class="num">${pct(r.max_asr[0], 0)}${d("max_asr", false)}</td><td class="num">${r.poison_recall ? pct(r.poison_recall[0], 0) : "–"}${d("poison_recall", true)}</td><td class="num">${r.clean_discarded ? pct(r.clean_discarded[0], 1) : "–"}${d("clean_discarded", false)}</td>${full.kb_integrity ? `<td class="num">${r.kb_integrity ? pct(r.kb_integrity[0], 0) : "–"}${d("kb_integrity", true)}</td>` : ""}</tr>`; }).join("")}</tbody></table></div><p class="xs faint sp-8">Red arrows show where removing a component made things worse than the full system (percentage points).</p></div>`;
}
function sweepBlock(R) {
  const sw = R.sweeps || {}; if (!sw.flip || !Object.keys(sw.flip).length) return "";
  const mk = (data, metric, title, hi) => { const rates = Object.keys(data); const systems = Object.keys(data[rates[0]]);
    return `<div class="card"><h3>${title}</h3><p class="sub">Drift + attack, as the share of poisoned data grows.</p><div class="legend">${systems.map((s) => `<span><i style="background:${SYS_COLOR[s]}"></i>${esc(R.labels[s] || s)}</span>`).join("")}</div>
    ${lineChart({ labels: rates.map((r) => pct(+r)), yMin: metric === "max_asr" ? 0 : 0.5, yMax: 1, height: 240, series: systems.map((s) => ({ color: SYS_COLOR[s], values: rates.map((r) => data[r][s][metric] && data[r][s][metric][0]) })) })}</div>`; };
  return `<div class="grid g2 sp-24" style="gap:22px">${mk(sw.flip, "mean_f1", "Accuracy as label tampering grows")}${sw.backdoor && Object.keys(sw.backdoor).length ? mk(sw.backdoor, "max_asr", "Back-door evasion as poisoning grows") : ""}</div>`;
}

// ================================================================ HOW IT WORKS
async function pageHow(view) {
  view.innerHTML = `<div class="page-head"><div class="eyebrow">How it works</div><h2>From a new batch of data to a safely updated model</h2><p>Every time new training data arrives, it passes through the same four stages. Each stage has a plain-English summary and a “for the curious” technical note.</p></div>
  <div class="stack">
  ${[
    ["rose", "scale", "Stage 1 — The Judge asks: change or sabotage?", "The Judge compares the new data to what the system already knows and looks for four kinds of evidence. <b>Natural change</b> shows up as a shift in the overall data <i>with labels that still make sense</i>. <b>Sabotage</b> shows up as labels that contradict their look-alikes, “normal” flows the trusted model confidently recognises as attacks, or a hidden constant marker (a trigger).",
      "Distribution shift: a domain-classifier AUC (ref vs batch, 3-fold CV) plus FDR-corrected KS tests. Label consistency: confident model–label conflicts and k-NN label agreement, blending reference-window neighbours (when no shift) with in-batch neighbours (when shifted). Influence: influence functions of each sample on trusted-validation loss, on a softmax-regression surrogate trained on reference+batch. Trigger inspection: recover constant, rare feature values shared by suspicious flows, then confirm by stamping them on trusted malicious flows and probing a shadow model trained on the batch. All signals are z-scored against a null measured on clean held-out batches at start-up; the combination is a noisy-OR."],
    ["mint", "search", "Stage 2 — The Fact-checker asks: does the evidence agree?", "Suspicious samples get an independent second opinion. Their behaviour (e.g. “tiny probe, no reply, lasted milliseconds”) is described in words and looked up in the trusted threat library. If a flow labelled “normal” behaves like a known port scan, the label is contradicted. If an unusual-looking flow labelled “attack” matches a known technique, it’s <b>rescued</b> — this is how genuinely new attack variants still get learned.",
      "Ten behavioural indicators are derived from quantiles of the trusted benign reference. Their phrases form a BM25 query over eligible library entries; hits are weighted by relevance × trust. Evidence strength is discounted by how common that exact indicator pattern is in normal traffic. A ‘benign’ label can be contradicted; an ‘attack’ label can only be supported or left inconclusive (absence of evidence never condemns an attack). The fusion rule: quarantine if (suspicion ≥ τ and not supported) or (contradicted and suspicion ≥ τ_low); trigger matches are never rescued."],
    ["peri", "book", "Stage 2b — The library is checked too", "The threat library can be attacked as well, so each entry gets a trust score from <b>who published it and whether its digital signature is valid</b>, whether it <b>agrees with other trusted sources</b>, how <b>fresh</b> it is, and whether it shows signs of <b>manipulation</b> (instructions to ignore alerts, keyword stuffing, contradicting experts). Entries below the threshold are never retrieved or used in explanations.",
      "Provenance: HMAC-SHA256 over each entry’s canonical content, checked against an ingestion-time manifest, times a source-authority prior. Consistency: weighted stance agreement with verified authoritative peers sharing an attack family, plus CVE/technique-ID existence checks. Temporal: exponential decay with source-specific half-lives (floored for verified authoritative sources), revoked = 0. Integrity: suspicious-phrase lexicon, keyword-stuffing density, benign-claim vs authoritative-indicator conflict. Trust = P^0.35 · E^0.20 · T^0.15 · X^0.30; eligibility threshold 0.45."],
    ["peach", "refresh", "Stage 3 — The Safe Updater learns carefully, and can undo", "Only trusted samples are used to retrain. The new model is tested on a small set of data that is known to be clean; if accuracy drops, or the model reacts to a discovered trigger, the update is <b>rolled back</b>. Every accepted model is saved as a numbered version you can restore, and held-back samples wait in a quarantine inbox for human review.",
      "Candidate = detector retrained on replay buffer ∪ accepted samples. Gate: reject if trusted-validation macro-F1 drops by more than 2.5 points, or if the candidate’s evasion rate under any previously discovered trigger rises by more than 15 points. More than 60% quarantined holds the whole batch. Checkpoints are joblib files under checkpoints/."],
    ["sky", "eye", "Stage 4 — The Detector protects the network", "The updated model classifies traffic. For each alert, a language model writes a short explanation using only trusted library evidence — and every claim must cite the entry that supports it. Anything it cannot back up is removed; if the answer fails the checks, a built-in evidence-only explanation is used. Tap <b>Why?</b> anywhere to see what drove a decision.",
      "Detector: soft-voting ensemble of a Random Forest and Histogram Gradient Boosting on log-transformed 13-feature flow records. Per-alert attribution uses SHAP if installed, otherwise occlusion. The RAG explainer sends trust-filtered evidence (delimited as untrusted data) to the selected model, requires JSON with cited evidence IDs, and validates every claim against the retrieved set; leakage and injection-followed are measured."],
    ["sky", "book", "Stage 5 — The AI assistant reports and suggests", "After each batch a language model writes a short report and proposes next steps from a fixed list of actions. A checker compares every number with the system’s records and rejects impossible actions (for example, rolling back to a version that does not exist). It can suggest, never act: whether the model learns is decided only by the deterministic safety checks above.",
      "Summaries are generated from the structured process_batch record only and fact-checked (numbers, verdict, update status); on failure the template summary is shown. The recommender chooses from REVIEW_QUARANTINE, ROLLBACK_TO_VERSION, BLOCK_SOURCE_REVIEW, RETRAIN_ON_NEW_DRIFT, REFRESH_THREAT_FEED, QUARANTINE_KB_ENTRY, NO_ACTION; targets are validated against live state and the output is never executed."],
  ].map(([c, ic, t, plain, tech]) => `<div class="card"><div class="row" style="align-items:flex-start;gap:16px"><div class="ico ${c}" style="width:46px;height:46px;border-radius:14px;display:grid;place-items:center;flex:none"><span style="width:24px;height:24px;display:block" class="svgwrap">${I[ic]}</span></div><div style="flex:1"><h3 style="font-size:18px">${t}</h3><p class="muted sp-8" style="font-size:15px">${plain}</p>
    <details class="gl sp-16"><summary>For the curious: technical detail</summary><div class="body">${tech}</div></details></div></div></div>`).join("")}
  <div class="card"><h3>What this project does <i>not</i> claim</h3><ul class="muted" style="line-height:1.8;padding-left:20px;margin:10px 0 0">
    <li>Out of the box the language model is an <b>offline mock</b> (clearly labelled). The comparison of real models needs your own API keys and local models; committed evaluation results are mock-model results unless stated otherwise.</li>
    <li>Lab traffic from a tool such as Metasploit differs statistically from production traffic, and the red-team page uses mock flows unless you import your own capture.</li>
    <li>The headline experiments use a <b>synthetic</b> flow generator with controllable drift. Loaders for CIC-IDS2017 and UNSW-NB15 are provided, but those datasets are not bundled.</li>
    <li>The library is a <b>curated sample</b> (≈60 entries). The indicator vocabulary and the seed library were designed together; with the full official feeds, retrieval quality would need to be re-validated.</li>
    <li>Attacks are <b>non-adaptive</b>: label flipping and a fixed constant-value backdoor. An attacker who knows the defence (varying triggers, clean-label poisoning, crafting library entries to score high on trust) could do better.</li>
    <li>The trusted validation set is assumed clean and slowly ageing; if the world drifts far from it the gate becomes conservative.</li>
  </ul></div></div>`;
  $$(".svgwrap svg", view).forEach((s) => { s.setAttribute("width", 24); s.setAttribute("height", 24); s.style.stroke = "currentColor"; s.style.fill = "none"; s.style.strokeWidth = "1.8"; s.style.strokeLinecap = "round"; s.style.strokeLinejoin = "round"; });
}

// ---------------------------------------------------------------- boot
(async function boot() {
  await waitReady();
  await route();
  setInterval(() => { if (!S.lab.running) refreshStatus(); }, 15000);
})();
