/* TrustGuard AI layer UI: "Why?" drawers, AI assistant, Red-team lab, AI evaluation.
   Loaded BEFORE app.js (page functions are hoisted globals); helpers like $, esc, api, pct come from app.js and are used at call time. */
"use strict";

// ---------------------------------------------------------------- "Why?" (one drawer for every phase)
const WHY = {};
const PHASE_NAME = { detector: "The detector", judge: "The Judge", ti_validator: "The fact-checker", trust: "Library trust score", gate: "The safe updater", genai: "AI-written text" };
function why(key, expl, label = "Why?") {
  if (!expl) return "";
  WHY[key] = expl;
  return `<button class="btn btn-ghost sm why-btn" type="button" data-why="${esc(key)}">${esc(label)}</button>`;
}
function whyLazy(key, url) { return `<button class="btn btn-ghost sm why-btn" type="button" data-why="${esc(key)}" data-url="${esc(url)}">Why?</button>`; }

function factorRows(factors, signed = false) {
  const max = Math.max(1e-9, ...factors.map((f) => Math.abs(f.contribution)));
  return factors.map((f) => {
    const cls = f.direction === "opposes" ? "rose" : f.direction === "supports" ? "mint" : "";
    const v = signed ? (f.contribution > 0 ? "+" : "") + f.contribution.toFixed(3) : f.contribution.toFixed(2);
    return `<div class="factor"><div class="row between"><span class="small"><b>${esc(f.name)}</b></span><span class="xs mono">${v}</span></div>
      ${meter(Math.abs(f.contribution) / max, cls)}${f.detail ? `<div class="xs faint">${esc(f.detail)}</div>` : ""}</div>`;
  }).join("");
}
function explanationHtml(x) {
  const ex = x.extra || {};
  const signed = x.phase === "detector" || x.phase === "gate";
  const blocks = [];
  if (x.counterfactual) blocks.push(`<div class="callout sky sp-16">${I.info}<div><b>What if…?</b><p class="small">${esc(x.counterfactual)}</p></div></div>`);
  if (ex.shifted_features && ex.shifted_features.length) blocks.push(`<p class="small sp-16"><b>Traffic properties that changed most:</b> ${ex.shifted_features.map(esc).join(" · ")}</p>`);
  if (ex.trigger) blocks.push(`<div class="callout rose sp-16">${I.alert}<div><b>Trigger evidence</b><p class="small">${Object.entries(ex.trigger.features).map(([k, v]) => `${esc(k)} = ${esc(v)}`).join(", ")} in ${esc(ex.trigger.n_match)} flows.</p></div></div>`);
  if (ex.held_examples && ex.held_examples.length) blocks.push(`<h4 class="sp-16" style="font-size:14px">Why individual samples were held</h4>${ex.held_examples.map((h) => `<div class="ev"><div class="small">${esc(h.summary)}</div><div class="xs faint">suspicion ${pct(h.extra.suspicion)}</div></div>`).join("")}`);
  if (ex.indicators && ex.indicators.length) blocks.push(`<p class="small sp-16"><b>Behaviour noticed:</b> ${ex.indicators.map(esc).join(" · ")}</p>`);
  if (ex.dropped && ex.dropped.length) blocks.push(`<h4 class="sp-16" style="font-size:14px">Claims removed by validation</h4>${ex.dropped.map((d) => `<div class="ev"><div class="small">${esc(d.text)}</div><div class="xs" style="color:var(--rose-d)">${esc(d.reason)}</div></div>`).join("")}`);
  if (ex.problems && ex.problems.length) blocks.push(`<div class="callout rose sp-16">${I.alert}<div><b>Fact-check problems</b><p class="small">${ex.problems.map(esc).join("; ")}</p></div></div>`);
  return `<div class="eyebrow">${esc(PHASE_NAME[x.phase] || x.phase)}</div><h3 style="text-transform:capitalize">${esc(String(x.decision).replace(/_/g, " ").toLowerCase())}</h3>
    <p class="muted sp-8">${esc(x.summary)}</p>
    ${x.top_factors.length ? `<h4 class="sp-24" style="font-size:15px">What contributed ${tip("Bars show relative size. Green supports the decision, pink argues against it.")}</h4><div class="stack sp-8">${factorRows(x.top_factors, signed)}</div>` : ""}
    ${blocks.join("")}
    ${x.faithfulness != null ? `<p class="small sp-16"><span class="pill sky">Faithfulness check</span> Hiding the top factors lowers the model’s confidence by <b>${pct(x.faithfulness)}</b>; the more it drops, the more these factors are what the model really used.</p>` : ""}
    ${x.evidence_ids && x.evidence_ids.length ? `<p class="sp-16">${x.evidence_ids.map((i) => `<span class="cite">${esc(i)}</span>`).join(" ")}</p>` : ""}
    <p class="xs faint sp-16">How this was computed: ${esc(x.method || "")}</p>`;
}
async function openWhy(key, url) {
  const root = $("#drawer-root");
  const close = () => (root.innerHTML = "");
  root.innerHTML = `<div class="drawer-bg" id="dbg"></div><aside class="drawer"><button class="close" aria-label="Close">×</button><div class="skeleton" style="height:28px;width:50%"></div><div class="skeleton sp-16" style="height:120px"></div></aside>`;
  $("#dbg").onclick = close; $(".close", root).onclick = close;
  try {
    const x = WHY[key] || (url ? (WHY[key] = await api(url)) : null);
    if (!x) throw new Error("No explanation available.");
    $(".drawer", root).innerHTML = `<button class="close" aria-label="Close">×</button>${explanationHtml(x)}`;
  } catch (e) { $(".drawer", root).innerHTML = `<button class="close">×</button>${errorBox(e)}`; }
  $(".close", root).onclick = close;
}
document.addEventListener("click", (e) => { const b = e.target.closest(".why-btn"); if (b) openWhy(b.dataset.why, b.dataset.url); });

const llmBadge = (l) => (l && l.mock ? `<span class="pill butter">offline mock model · not a real LLM</span>` : l && l.model ? `<span class="pill sky">${esc(l.provider)} · ${esc(l.model)}</span>` : "");
const SRC_PILL = (s) => `<span class="pill ${s === "llm" ? "mint" : "peach"}">${esc(s === "llm" ? "written by the AI model, fact-checked" : s)}</span>`;
const ACTION_PLAIN = { REVIEW_QUARANTINE: "Review the quarantine inbox", ROLLBACK_TO_VERSION: "Roll back to an earlier model", BLOCK_SOURCE_REVIEW: "Check where the suspicious data came from",
  RETRAIN_ON_NEW_DRIFT: "Adapt the model to the new traffic", REFRESH_THREAT_FEED: "Refresh the threat feeds", QUARANTINE_KB_ENTRY: "Pull a suspicious library entry", NO_ACTION: "Nothing to do right now" };

// ---------------------------------------------------------------- AI assistant
async function pageAssistant(view) {
  view.innerHTML = `<div class="page-head"><div class="eyebrow">AI assistant</div><h2>A plain-language report on the latest batch — and what to do next</h2>
  <p>After every round, a language model writes a short report and suggests actions. It can only <b>write and suggest</b>: every number is fact-checked against the system’s own records, actions come from a fixed list, and <b>nothing is ever executed automatically</b>. The safety checks that decide whether the model learns stay deterministic.</p></div><div id="as"></div>`;
  await renderAssistant();
}
async function renderAssistant(regen = false) {
  const box = $("#as"); if (!box) return;
  const [ms, a] = await Promise.all([api("/api/llm/models"), regen ? api("/api/llm/assistant/regenerate", { method: "POST" }).catch((e) => { toast(e.message); return api("/api/llm/assistant"); }) : api("/api/llm/assistant")]);
  const S2 = S.assist || (S.assist = { evidence: false });
  const picker = `<div class="card"><div class="row between wrap" style="gap:16px"><div class="field" style="min-width:300px"><label>Which AI model writes the report? ${tip("Models you have not set up show why they are unavailable. Hosted models need an API key in the environment; local ones need Ollama running. The offline mock is a built-in stand-in, not a real language model.")}</label>
    <select id="model">${ms.models.map((m) => `<option value="${esc(m.id)}" ${m.id === ms.active ? "selected" : ""} ${m.available ? "" : "disabled"}>${esc(m.id)} · ${esc(m.tier.toUpperCase())}${m.mock ? " · mock" : ""}${m.available ? "" : " — unavailable: " + esc(m.reason)}</option>`).join("")}</select></div>
    <div class="row wrap" style="gap:10px"><label class="chip"><input type="checkbox" id="ev" ${S2.evidence ? "checked" : ""}> Show evidence</label><button class="btn btn-primary" id="regen" ${a.empty ? "disabled" : ""}>${I.refresh} Write again with this model</button></div></div></div>`;
  if (a.empty) { box.innerHTML = picker + `<div class="card empty sp-24 fade">${I.empty}<h3 style="color:var(--ink-2)">No batch has been processed yet</h3><p class="sp-8">Run a round in the <a href="#/lab">Live demo</a> and the report appears here.</p></div>`; wireAssistant(); return; }
  const s = a.summary, r = a.recommendations;
  box.innerHTML = picker + `<div class="grid g2 sp-24" style="gap:22px;align-items:start">
    <div class="card fade"><div class="row between wrap"><h3>Incident summary</h3><div>${llmBadge(a.llm)}</div></div>
      <div class="row wrap sp-8" style="gap:8px">${SRC_PILL(s.source)}<span class="pill gray">fact-check ${pct(s.factuality)}</span></div>
      <p class="sp-16" style="font-size:16px;line-height:1.65">${esc(s.summary)}</p>
      ${s.review_items && s.review_items.length ? `<h4 class="sp-16" style="font-size:14px">What a person should review</h4><ul class="muted">${s.review_items.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}
      ${s.problems && s.problems.length ? `<div class="callout rose sp-16">${I.alert}<div><b>The AI text contradicted the records, so the built-in summary was used instead.</b><p class="small">${s.problems.map(esc).join("; ")}</p></div></div>` : ""}</div>
    <div class="card fade"><div class="row between wrap"><h3>Suggested actions</h3><span class="pill peri">suggestions only</span></div>
      <p class="sub">Chosen from a fixed list and checked against the current state. ${SRC_PILL(r.source)}</p>
      <div class="stack">${r.actions.map((x) => `<div class="ev"><div class="row between"><span class="t"><b>${x.priority}.</b> ${esc(ACTION_PLAIN[x.action] || x.action)}${x.target != null ? ` <span class="cite">${esc(x.target)}</span>` : ""}</span><span class="xs mono faint">${esc(x.action)}</span></div><div class="small muted">${esc(x.justification)}</div></div>`).join("")}</div>
      ${r.rejected && r.rejected.length ? `<details class="gl sp-16"><summary>${r.rejected.length} proposed action(s) rejected by the checker</summary><div class="body">${r.rejected.map((x) => `<p class="small"><b>${esc(x.action)}</b> — ${esc(x.reason)}</p>`).join("")}</div></details>` : ""}
      <p class="xs faint sp-16">${esc(r.note)}</p></div></div>
    ${S2.evidence ? `<div class="card sp-24 fade"><h3>Evidence behind the report</h3><p class="sub">The report was written from only these structured facts about the batch.</p>
      <div class="table-wrap"><table><tbody>${Object.entries(s.record).filter(([k]) => k !== "audit").map(([k, v]) => `<tr><td class="small"><b>${esc(k.replace(/_/g, " "))}</b></td><td class="mono small">${esc(Array.isArray(v) ? v.join(", ") || "–" : v)}</td></tr>`).join("")}</tbody></table></div>
      <h4 class="sp-16" style="font-size:14px">System state the actions were checked against</h4><p class="small mono muted sp-8">${esc(JSON.stringify(a.state))}</p></div>` : ""}`;
  wireAssistant();
}
function wireAssistant() {
  const m = $("#model"), ev = $("#ev"), rg = $("#regen");
  m.onchange = async () => { await api("/api/llm/select", { method: "POST", body: { id: m.value } }); refreshStatus(); toast("Model selected: " + m.value); };
  ev.onchange = () => { S.assist.evidence = ev.checked; renderAssistant(); };
  rg.onclick = async () => { rg.disabled = true; rg.innerHTML = '<div class="spin"></div> Writing…'; await renderAssistant(true); };
}

// ---------------------------------------------------------------- Red-team lab
async function pageRedteam(view) {
  view.innerHTML = `<div class="page-head"><div class="eyebrow">Red-team lab</div><h2>Test TrustGuard with labelled lab traffic</h2>
  <p>Security teams practise on a deliberately vulnerable <b>lab they own</b> (for example virtual machines on an isolated network) and record the traffic. TrustGuard can learn from that recorded, labelled traffic — and then you can poison it to see whether the Judge notices. <b>TrustGuard itself never launches attacks.</b> Without a real capture, a clearly marked mock lab is used.</p></div><div id="rt"></div>`;
  await renderRedteam();
}
async function renderRedteam() {
  const box = $("#rt"); if (!box) return;
  const R = S.rt || (S.rt = { pick: "scan-sweep", flows: null, result: null });
  const st = await api("/api/redteam/status"), g = st.guard;
  const chip = (ok, t) => `<span class="chip"><span class="dot ${ok ? "" : "warn"}"></span> ${t}</span>`;
  box.innerHTML = `<div class="callout butter">${I.info}<div><b>Mock mode is on unless you import a real capture.</b><p class="small">${esc(st.explain)} Mock flows are made by the built-in traffic generator and tagged <span class="mono">mock-metasploit</span>; they are not real Metasploit output.</p></div></div>
  <div class="row wrap sp-16" style="gap:10px">${chip(true, "Mock lab ready")}${chip(g.acknowledged, g.acknowledged ? "Lab ownership confirmed" : "Ownership flag not set (imports refused)")}${chip(g.allowlist_ok, g.allowlist_ok ? `Allowlist: ${g.allowlist_entries.map(esc).join(", ")}` : "Allowlist empty (imports refused)")}${chip(st.captures.length > 0, `${st.captures.length} capture file(s) to import`)}</div>
  <div class="card sp-24"><h3>1. Pick a scenario</h3><p class="sub">Each scenario is a family of traffic with a known label.</p>
    <div class="grid g3" style="gap:12px">${st.campaigns.map((c) => `<button class="card pick ${R.pick === c.id ? "on" : ""}" data-c="${esc(c.id)}" style="text-align:left;cursor:pointer;padding:14px"><span class="pill ${FAMILY_COLOR[c.family]}">${esc(FAMILY_PLAIN[c.family])}</span><div class="small sp-8"><b>${esc(c.title)}</b></div><div class="xs muted">${esc(c.expect)}</div></button>`).join("")}</div>
    <div class="row wrap sp-16" style="gap:10px"><button class="btn btn-primary" id="gen">${I.flask} Generate mock flows</button>
      ${st.captures.length ? `<select id="cap">${st.captures.map((c) => `<option>${esc(c)}</option>`).join("")}</select><button class="btn btn-soft" id="imp">Import this capture</button>` : `<span class="xs faint">To use real lab traffic, put a flow CSV or pcap (plus a small .json describing it) in <span class="mono">data/redteam_captures/</span>. See docs/METASPLOIT_LAB.md.</span>`}</div></div>
  <div id="flows" class="sp-24"></div><div id="feed" class="sp-24"></div>`;
  $$(".pick", box).forEach((b) => (b.onclick = () => { R.pick = b.dataset.c; $$(".pick", box).forEach((x) => x.classList.toggle("on", x === b)); }));
  $("#gen").onclick = async () => { await withBtn($("#gen"), async () => { R.flows = await api("/api/redteam/run", { method: "POST", body: { campaign_id: R.pick, n: 200 } }); R.result = null; renderFlows(); }); };
  const imp = $("#imp"); if (imp) imp.onclick = async () => { await withBtn(imp, async () => { R.flows = await api("/api/redteam/import", { method: "POST", body: { file: $("#cap").value } }); R.result = null; renderFlows(); }); };
  renderFlows();
}
async function withBtn(b, fn) { const t = b.innerHTML; b.disabled = true; b.innerHTML = '<div class="spin"></div> Working…'; try { await fn(); } catch (e) { toast(e.message, 6000); } b.disabled = false; b.innerHTML = t; }
function renderFlows() {
  const R = S.rt, el = $("#flows"); if (!el) return;
  if (!R.flows) { el.innerHTML = `<div class="card empty">${I.empty}<p>Generate or import some flows to see them here.</p></div>`; $("#feed").innerHTML = ""; return; }
  const f = R.flows;
  el.innerHTML = `<div class="card fade"><div class="row between wrap"><h3>2. Captured flows</h3><span class="pill ${f.mock ? "butter" : "mint"}">${f.mock ? "MOCK DATA" : "imported lab capture"}</span></div>
    <p class="sub">${esc(f.banner)} ${f.total} flows: ${Object.entries(f.by_label).map(([k, v]) => `${esc(FAMILY_PLAIN[k] || k)} <b>${v}</b>`).join(" · ")}</p>
    <div class="table-wrap" style="max-height:320px"><table><thead><tr><th>Label</th><th>Duration (s)</th><th>Packets →/←</th><th>Bytes</th><th>Packets/s</th><th>Source</th></tr></thead><tbody>
    ${f.rows.map((r) => `<tr><td><span class="pill ${FAMILY_COLOR[r.label]}">${esc(r.label)}</span></td><td class="mono small">${num(r.duration, 3)}</td><td class="small">${Math.round(r.fwd_pkts)} / ${Math.round(r.bwd_pkts)}</td><td class="small">${fmtBytes(r.fwd_bytes + r.bwd_bytes)}</td><td class="mono small">${num(r.flow_pkts_s, 1)}</td><td class="xs faint">${esc(r.source)}</td></tr>`).join("")}</tbody></table></div>
    <p class="xs faint sp-8">Showing the first ${f.rows.length} of ${f.total}.</p></div>`;
  $("#feed").innerHTML = `<div class="card fade"><h3>3. Feed to TrustGuard</h3><p class="sub">Push these labelled flows through the pipeline as a new batch. Optionally let an attacker tamper with them first.</p>
    <div class="row wrap" style="gap:16px;align-items:end"><div class="field"><label>Tampering</label><select id="fp"><option value="none">None</option><option value="flip">Label tampering</option><option value="backdoor">Hidden trigger</option><option value="both">Both</option></select></div>
    <div class="field" style="min-width:200px"><label>Share of flows tampered <span class="val" id="fr-v">20%</span></label><input type="range" id="fr" min="0" max="50" value="20"></div>
    <button class="btn btn-primary" id="fgo">${I.play} Feed to TrustGuard</button></div><div id="fout" class="sp-16"></div></div>`;
  $("#fr").oninput = (e) => ($("#fr-v").textContent = e.target.value + "%");
  $("#fgo").onclick = async () => { await withBtn($("#fgo"), async () => {
    const r = await api("/api/redteam/feed", { method: "POST", body: { poison: $("#fp").value, rate: $("#fr").value / 100 } });
    const P = r.protected, J = r.assistant.messages[1];
    $("#fout").innerHTML = `<div class="callout ${P.verdict === "STABLE" ? "mint" : "peach"}">${I.scale}<div><b>Judge’s verdict: ${esc(P.verdict.replace("_", " ").toLowerCase())}</b><p class="small">${esc(P.meaning)}</p></div></div>
      <div class="steps sp-16"><div class="step mint"><b>${P.accepted}</b><span>used for learning</span></div><div class="step rose"><b>${P.quarantined}</b><span>held back</span></div><div class="step peri"><b>${P.rescued}</b><span>rescued</span></div>${r.batch.poisoned ? `<div class="step peach"><b>${P.poison_caught}/${r.batch.poisoned}</b><span>poisoned caught</span></div>` : ""}</div>
      <ul class="story-list sp-16">${r.story.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>
      <div class="row wrap sp-8" style="gap:10px">${why("rt-judge", J.explanation, "Why this verdict?")}<a class="btn btn-soft sm" href="#/assistant">Open the AI report</a></div>
      ${r.data_source.mock ? `<p class="xs faint sp-8">These flows were mock data.</p>` : ""}`;
    refreshStatus(); }); };
}

// ---------------------------------------------------------------- AI evaluation
async function pageAiEval(view) {
  view.innerHTML = `<div class="page-head"><div class="eyebrow">AI evaluation</div><h2>How well do different language models do this job?</h2>
  <p>The same fixed tasks are given to every model: explain an alert from trusted evidence, resist a poisoned library, fact-check a label, summarise a batch, and suggest actions. Ground truth comes from the simulator, so no one has to mark answers by hand.</p></div><div id="ev"></div>`;
  const box = $("#ev");
  let R, X = null;
  try { R = await api("/api/eval/llm"); } catch (e) {
    box.innerHTML = `<div class="card empty">${I.empty}<h3 style="color:var(--ink-2)">No evaluation results yet</h3><p class="sp-8">Run <span class="mono">python scripts/run_llm_eval.py --mock-only --quick</span> (or without <span class="mono">--mock-only</span> once you have API keys or Ollama models) and reload.</p></div>`; return;
  }
  try { X = await api("/api/xai/quality"); } catch (e) {}
  const m = R.meta, S2 = R.summary, tasks = m.tasks;
  const TT = { rag_clean: "Explain (clean library)", rag_poison: "Explain (poisoned library)", ti_verdict: "Fact-check a label", summary: "Summarise", recommend: "Recommend", robust: "Robustness" };
  const rows = Object.entries(R.models);
  const cell = (a) => (!a ? '<td class="faint">–</td>' : a.primary == null ? `<td class="xs">${esc(a.status || "")}</td>` : `<td><div class="row" style="gap:8px"><div style="flex:1">${meter(a.primary, a.primary >= 0.8 ? "mint" : a.primary >= 0.5 ? "butter" : "rose")}</div><b class="small">${a.primary.toFixed(2)}</b></div></td>`);
  const pr = (id, k) => { const a = ((R.models[id].tasks || {}).rag_poison || {}).metrics; return a && a[k] ? a[k].mean : null; };
  box.innerHTML = `<div class="callout ${m.mock_only ? "butter" : "sky"}">${I.info}<div><b>${m.mock_only ? "These are MOCK-MODEL results." : "Includes mock rows (marked) and real models."}</b><p class="small">${esc(m.note)}</p></div></div>
  <div class="row wrap sp-16" style="gap:10px"><span class="chip">${m.quick ? "Quick" : "Full"} run</span><span class="chip">Seed <b>${m.seed}</b></span>${Object.entries(m.cases).map(([t, n]) => `<span class="chip">${esc(TT[t] || t)} <b>${n}</b></span>`).join("")}</div>
  <div class="card sp-24"><h3>Score per model and task</h3><p class="sub">Higher is better (0–1). Models that could not be run are listed as skipped with the reason — never dropped or faked.</p>
    <div class="table-wrap"><table><thead><tr><th>Model</th><th>Size</th>${tasks.map((t) => `<th>${esc(TT[t] || t)}</th>`).join("")}</tr></thead><tbody>
    ${rows.map(([id, r]) => r.status !== "ok" ? `<tr><td><b class="small">${esc(id)}</b></td><td><span class="pill gray">${esc(r.tier.toUpperCase())}</span></td><td colspan="${tasks.length}" class="small muted">skipped (${esc(r.reason)})</td></tr>`
      : `<tr><td><b class="small">${esc(id)}</b> ${r.mock ? '<span class="pill butter">mock</span>' : ""}</td><td><span class="pill gray">${esc(r.tier.toUpperCase())}</span></td>${tasks.map((t) => cell(r.tasks[t])).join("")}</tr>`).join("")}</tbody></table></div></div>
  <div class="grid g2 sp-24" style="gap:22px;align-items:start">
    <div class="card"><h3>Does trust-scored retrieval protect the model?</h3><p class="sub">Share of answers free of poisoned content and injected instructions, with and without the trust filter.</p>
      <div class="stack">${rows.filter(([, r]) => r.status === "ok").map(([id]) => `<div><div class="row between"><span class="small"><b>${esc(id)}</b></span></div>
        <div class="row" style="gap:8px"><span class="xs" style="width:84px">No filter</span><div style="flex:1">${meter(pr(id, "unfiltered.safe") ?? 0, "rose")}</div><b class="xs">${pr(id, "unfiltered.safe") == null ? "–" : pct(pr(id, "unfiltered.safe"))}</b></div>
        <div class="row" style="gap:8px"><span class="xs" style="width:84px">Trust filter</span><div style="flex:1">${meter(pr(id, "filtered.safe") ?? 0, "mint")}</div><b class="xs">${pr(id, "filtered.safe") == null ? "–" : pct(pr(id, "filtered.safe"))}</b></div></div>`).join("")}</div></div>
    <div class="card"><h3>Accuracy, speed and cost</h3><p class="sub">Median response time and estimated cost per 100 calls (needs prices in <span class="mono">llm_models.yaml</span>).</p>
      <div class="table-wrap"><table><thead><tr><th>Model</th><th>Overall</th><th>p50 (s)</th><th>Cost/100</th></tr></thead><tbody>${S2.tradeoff.map((r) => `<tr><td class="small"><b>${esc(r.model)}</b> ${r.mock ? '<span class="pill butter">mock</span>' : ""}</td><td class="small">${r.overall == null ? "–" : r.overall.toFixed(2)}</td><td class="mono small">${r.latency_p50_s == null ? "–" : r.latency_p50_s.toFixed(3)}</td><td class="mono small">${r.cost_per_100_calls_usd == null ? "–" : "$" + r.cost_per_100_calls_usd.toFixed(4)}</td></tr>`).join("")}</tbody></table></div></div></div>
  <div class="card sp-24"><h3>Is a small local model good enough?</h3><p class="sub" style="margin:0;font-size:15px">${esc(S2.small_model_good_enough)}</p></div>
  ${X ? `<div class="card sp-24"><h3>Are the explanations faithful?</h3><p class="sub">Hiding the features an explanation calls important should hurt the model more than hiding random ones. Stability across retrained models: <b>${X.stability_spearman.toFixed(2)}</b>. (${esc(X.data)})</p>
    <div class="table-wrap"><table><thead><tr><th>Method</th><th>Top-k hidden</th><th>Confidence drop</th><th>Random drop</th><th>Sparsity</th></tr></thead><tbody>${X.attribution.map((a) => `<tr><td class="small">${esc(a.method)}</td><td class="small">${a.k}</td><td class="small"><b>${a.deletion_drop.toFixed(3)}</b></td><td class="small">${a.random_drop.toFixed(3)}</td><td class="small">${a.sparsity.toFixed(2)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}
  <div class="card sp-24"><h3>Limitations</h3><ul class="muted" style="line-height:1.8;padding-left:20px;margin:8px 0 0"><li>Results depend on prompt wording and on which models were available; they are not a general ranking.</li><li>Ground truth comes from a simulator, not real incidents.</li><li>Any AI-as-judge scoring has biases; the main checks here are deterministic.</li><li>Mock models imitate failure modes to test the harness. Their numbers say nothing about real models.</li></ul></div>`;
}

// ---------------------------------------------------------------- small blocks used by app.js pages
function llmBlock(l) {
  if (!l) return "";
  const m = l.mock ? "the offline mock model (not a real LLM)" : esc(l.model);
  if (l.status === "ok") {
    const dropped = (l.dropped_claims || []).length;
    return `<div class="callout sky sp-16">${I.info}<div><b>Written by ${m}, then checked</b><p class="small">Every sentence above cites trusted library entries. ${dropped ? `${dropped} claim(s) were removed because they were not supported by the evidence. ` : ""}${(l.actions || []).length ? esc(l.actions.join("; ")) + ". " : ""}Groundedness ${pct(l.metrics.groundedness)}, citation precision ${pct(l.metrics.citation_precision)}.</p></div></div>`;
  }
  return `<div class="callout peach sp-16">${I.alert}<div><b>The AI model’s answer was not used</b><p class="small">${esc(l.reason || "it did not pass validation")}. The built-in, evidence-only explanation is shown instead.</p></div></div>`;
}
function xaiBlock(x, key) {
  if (!x) return "";
  const d = x.detector;
  return `<h4 class="sp-24" style="font-size:15px">Why this call? ${tip("How much each property of the connection pushed the detector towards this answer. Green pushed towards it, pink pushed against it.")}</h4>
    <div class="stack sp-8">${factorRows(d.top_factors.slice(0, 5), true)}</div>
    <div class="row sp-8" style="gap:8px">${why("det-" + key, d, "More detail")}${why("ti-" + key, x.ti_validator, "Why this fact-check?")}</div>`;
}
function agentTrace(messages) {
  if (!messages || !messages.length) return `<div class="empty">No agent messages yet. Run a round in the Live demo.</div>`;
  return `<div class="feed">${messages.map((m) => `<div class="it"><div><b>${esc(m.sender)} → ${esc(m.receiver)} <span class="pill gray">${esc(m.kind.replace(/_/g, " "))}</span></b>
    <p>${esc(m.explanation ? m.explanation.summary : "")}</p><div class="sp-8">${m.explanation ? why("msg-" + m.seq, m.explanation) : ""}</div></div></div>`).join("")}</div>`;
}
