(function () {
  "use strict";
  const R = window.RESULTS, A = window.ALERTS;
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const f = (v, d = 2) => Number(v).toFixed(d);
  const signed = (v, d = 2) => (v > 0 ? "+" : "") + f(v, d);
  const pct = (v, d = 0) => f(100 * v, d) + "%";
  const nice = (s) => String(s).replace(/_/g, " ");
  const num = (v) => Number(v).toLocaleString("en-IN");
  const dot = (s) => `<span class="dot ${esc(s)}"></span>${esc(s)}`;
  function table(id, head, rows) { // head: [label, isNumber]
    const cell = (tag, v, i) => `<${tag}${head[i][1] ? ' class="num"' : ""}>${v}</${tag}>`;
    $(id).innerHTML = `<thead><tr>${head.map((h, i) => cell("th", h[0], i)).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((v, i) => cell("td", v, i)).join("")}</tr>`).join("")}</tbody>`;
  }

  // ---- overview ----
  const spreadOf = (prefix, w) => R.spreads.find((s) => s.variant.startsWith(prefix) && s.window === w);
  const m = R.metrics, sent = R.stream.find((s) => s.check === "Sentiment");
  const day0 = spreadOf("main", "day0"), post = spreadOf("main", "post");
  const ci = (s) => `95% interval ${f(s.ci_low_pct)} to ${f(s.ci_high_pct)}`;
  $("tiles").innerHTML = [
    ["Sentiment on benchmark", f(m.test_macro_f1, 3), `macro-F1 on ${num(m.n_test)} unseen labelled headlines`],
    ["Sentiment on the news sample", `${sent.correct}%`, `correct out of ${sent.n}; AI-labelled spot check`],
    ["News-day gap", signed(day0.spread_pct) + " pts", `positive minus negative news; ${f(spreadOf("much stricter", "day0").spread_pct)} with a stricter filter`],
    ["Days 1 to 5 after", signed(post.spread_pct) + " pts", `no clear follow-through; ${ci(post)}`],
  ].map(([a, b, c]) => `<div class="tile"><span>${a}</span><b>${b}</b><span>${c}</span></div>`).join("");
  $("funnel").textContent = `${num(R.funnel.raw_rows)} raw headlines became ${num(R.funnel.company_headline_pairs)} company-headline pairs, ${num(R.study.stock_day_events)} stock-day observations and ${num(R.n_alerts)} alerts.`;
  $("trywarn").textContent = `Expect mistakes: on a sample of real news, sentiment was right ${sent.correct} times in ${sent.n}, and confidence was overstated. The last example is a known mistake: a narrowing loss is good news.`;

  // ---- try a headline ----
  let model = null;
  const examples = ["Lupin shares fall after USFDA observations", "L&T bags Rs 2,000 crore order", "Tata Steel net loss widens in Q3", "Yes Bank CFO resigns", "Wipro to announce results on Friday", "TTML narrows down net loss in Q3"];
  $("examples").innerHTML = examples.map((e) => `<button type="button">${esc(e)}</button>`).join("");
  $("examples").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") { $("headline").value = e.target.textContent; analyse(); } });
  $("form").addEventListener("submit", (e) => { e.preventDefault(); analyse(); });
  function loadModel() { // the 1.7 MB model is fetched only when this tab is opened
    if (loadModel.started) return;
    loadModel.started = true;
    const s = document.createElement("script");
    s.src = "data/model.js";
    s.onload = () => { model = window.NewsNLP.create(window.MODEL); analyse(); };
    s.onerror = () => { loadModel.started = false; $("result").innerHTML = "<p>The model did not load. Check your connection and reopen this tab.</p>"; };
    document.body.appendChild(s);
  }
  function analyse() {
    if (!model) return;
    const text = $("headline").value.trim();
    if (!text) { $("result").innerHTML = '<p class="note">Type a headline first.</p>'; return; }
    const r = model.predict(text);
    const weak = r.knownFeatures < 5 ? '<p class="note">The model recognises very little of this text, so ignore the result.</p>' : "";
    $("result").innerHTML = `<div class="card"><div class="verdict"><span class="dot ${r.label}"></span><em>${r.label}</em> · ${pct(r.confidence)} confidence</div>${weak}
      ${r.classes.map((c, i) => `<div class="bar"><span>${c}</span><div><i class="${c}" style="width:${100 * r.proba[i]}%"></i></div><span>${pct(r.proba[i])}</span></div>`).join("")}
      <dl><dt>Companies</dt><dd>${r.companies.map((c) => `${esc(c.name)} (${esc(c.sector)})`).join(", ") || "none of the 140 tracked"}</dd>
      <dt>Events</dt><dd>${r.events.map(nice).join(", ") || "none"}</dd>
      <dt>Price-move report</dt><dd>${r.priceMove ? "yes: excluded from the study" : "no"}</dd>
      <dt>Market commentary</dt><dd>${r.marketWrap ? "yes: excluded from the study" : "no"}</dd>
      <dt>Text the model reads</dt><dd>${esc(r.masked)}</dd>
      <dt>Phrases behind it</dt><dd>${r.phrases.map((p) => `“${esc(p.phrase)}” (${f(p.weight)})`).join(", ") || "no single word stands out"}</dd></dl></div>`;
  }

  // ---- alerts ----
  let shown = 25;
  $("alertnote").textContent = `The latest ${num(A.length)} of ${num(R.n_alerts)} alerts, from ${A.at(-1).datetime.slice(0, 10)} to ${A[0].datetime.slice(0, 10)}. "Past impact" is the average abnormal return on the news day and the next, for earlier news of the same type and sentiment. It is not a forecast.`;
  [...new Set(A.map((a) => a.company))].sort().forEach((c) => $("company").add(new Option(c, c)));
  function drawAlerts() {
    const q = $("q").value.trim().toLowerCase(), c = $("company").value, s = $("sent").value, k = Number($("conf").value);
    const rows = A.filter((a) => (!q || a.headline.toLowerCase().includes(q)) && (!c || a.company === c) && (!s || a.sentiment === s) && a.confidence >= k);
    $("count").textContent = rows.length ? `Showing ${Math.min(shown, rows.length)} of ${rows.length} matches` : "No alerts match these filters.";
    table("alerttable", [["Date"], ["Company"], ["Headline"], ["Sentiment"], ["Event"], ["Relevance", 1], ["Confidence", 1], ["Past impact", 1]],
      rows.slice(0, shown).map((a) => [esc(a.datetime.slice(0, 10)), esc(a.company), esc(a.headline), dot(a.sentiment), esc(nice(a.events.replace(/;/g, ", "))), f(a.relevance), f(a.confidence), a.hist === null ? "–" : `${signed(a.hist)}% <small>(n=${a.hist_n})</small>`]));
    $("more").hidden = rows.length <= shown;
  }
  ["q", "company", "sent", "conf"].forEach((id) => $(id).addEventListener("input", () => { shown = 25; drawAlerts(); }));
  $("more").addEventListener("click", () => { shown += 50; drawAlerts(); });

  // ---- charts (plain SVG, redrawn to the width available) ----
  const SERIES = [["positive", "var(--pos)"], ["neutral", "var(--neu)"], ["negative", "var(--neg)"]];
  const line = (x1, y1, x2, y2, extra = 'stroke="var(--line)"') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" ${extra}/>`;
  const text = (x, y, s, anchor = "middle", cls = "") => `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${esc(s)}</text>`;
  function ticksFor(lo, hi) {
    const raw = (hi - lo) / 5, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= raw);
    const out = [];
    for (let v = Math.floor(lo / step) * step; v <= hi + step * 0.999; v += step) out.push(+v.toFixed(6));
    return out;
  }
  function tooltip(box, html, x, y) {
    let t = box.querySelector(".tip");
    if (!t) { t = document.createElement("div"); t.className = "tip"; box.appendChild(t); }
    t.innerHTML = html; t.hidden = false;
    t.style.left = Math.max(0, Math.min(x + 12, box.clientWidth - t.offsetWidth)) + "px";
    t.style.top = Math.max(0, y - t.offsetHeight - 8) + "px";
  }
  function drawCurves() {
    const box = $("curves"), set = R.curves[$("curveset").value], W = Math.max(box.clientWidth, 280), H = 320, L = 48, Rm = 12, T = 22, B = 40;
    // one shared scale for both headline sets, so switching shows the true difference in size
    const all = Object.values(R.curves).flatMap((c) => Object.values(c).flatMap((s) => s.car));
    const ticks = ticksFor(Math.min(0, ...all), Math.max(0, ...all)), lo = ticks[0], hi = ticks.at(-1);
    const X = (i) => L + (i / (R.days.length - 1)) * (W - L - Rm), Y = (v) => T + ((hi - v) / (hi - lo)) * (H - T - B);
    let s = ticks.map((v) => line(L, Y(v), W - Rm, Y(v)) + text(L - 8, Y(v) + 4, f(v, 1), "end")).join("");
    s += line(L, Y(0), W - Rm, Y(0), 'stroke="var(--ink2)"') + text(0, 10, "per cent", "start");
    const z = R.days.indexOf(0);
    s += line(X(z), T, X(z), H - B, 'stroke="var(--ink2)" stroke-dasharray="4 4"');
    s += R.days.map((d, i) => text(X(i), H - B + 18, d)).join("") + text((L + W - Rm) / 2, H - 4, "trading days from the news");
    for (const [name, colour] of SERIES) {
      s += `<polyline fill="none" stroke="${colour}" stroke-width="2" points="${set[name].car.map((v, i) => `${X(i)},${Y(v)}`).join(" ")}"/>`;
      s += set[name].car.map((v, i) => `<circle cx="${X(i)}" cy="${Y(v)}" r="4" fill="${colour}" stroke="var(--bg)" stroke-width="2"/>`).join("");
    }
    s += `<line class="cross" y1="${T}" y2="${H - B}" stroke="var(--ink2)" visibility="hidden"/>`;
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Cumulative abnormal return by sentiment, from five days before to five days after the news">${s}</svg>`;
    const svg = box.firstChild, cross = svg.querySelector(".cross");
    svg.addEventListener("pointermove", (e) => {
      const b = svg.getBoundingClientRect(), px = ((e.clientX - b.left) / b.width) * W;
      const i = Math.max(0, Math.min(R.days.length - 1, Math.round(((px - L) / (W - L - Rm)) * (R.days.length - 1))));
      cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("visibility", "visible");
      tooltip(box, `<b>Day ${R.days[i]}</b><br>` + SERIES.map(([n]) => `${dot(n)}: ${signed(set[n].car[i])}%`).join("<br>"), e.clientX - b.left, e.clientY - b.top);
    });
    svg.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); const t = box.querySelector(".tip"); if (t) t.hidden = true; });
    $("curvelegend").innerHTML = SERIES.map(([n]) => `<span>${dot(n)} (${num(set[n].n)} cases)</span>`).join("");
    table("curvetable", [["Day", 1], ...SERIES.map(([n]) => [n, 1])], R.days.map((d, i) => [d, ...SERIES.map(([n]) => signed(set[n].car[i]))]));
  }
  const WINDOWS = [["pre", "5 days before"], ["day0", "News day"], ["day0_1", "News day + next"], ["post", "Days 1 to 5 after"]];
  const variants = [...new Set(R.spreads.map((s) => s.variant))];
  variants.forEach((v) => $("variant").add(new Option(v, v)));
  function drawSpread() {
    const box = $("spread"), W = Math.max(box.clientWidth, 280), L = 128, Rm = 56, row = 46, H = WINDOWS.length * row + 40;
    const lo0 = Math.min(0, ...R.spreads.map((s) => s.ci_low_pct)), hi0 = Math.max(...R.spreads.map((s) => s.ci_high_pct));
    const ticks = ticksFor(lo0, hi0), lo = ticks[0], hi = ticks.at(-1), X = (v) => L + ((v - lo) / (hi - lo)) * (W - L - Rm);
    let s = ticks.filter((v) => W > 520 || Math.round(v / (ticks[1] - ticks[0])) % 2 === 0).map((v) => line(X(v), 0, X(v), H - 36) + text(X(v), H - 20, v)).join("");
    s += line(X(0), 0, X(0), H - 36, 'stroke="var(--ink2)"') + text((L + W - Rm) / 2, H - 2, "gap in percentage points");
    const chosen = WINDOWS.map(([w, label], i) => ({ label, y: i * row + row / 2, d: R.spreads.find((r) => r.variant === $("variant").value && r.window === w) }));
    for (const c of chosen) {
      s += text(L - 10, c.y + 4, c.label, "end");
      s += line(X(c.d.ci_low_pct), c.y, X(c.d.ci_high_pct), c.y, 'stroke="var(--pos)" stroke-width="2"');
      s += `<circle cx="${X(c.d.spread_pct)}" cy="${c.y}" r="5" fill="var(--pos)" stroke="var(--bg)" stroke-width="2"/>`;
      s += text(W, c.y + 4, signed(c.d.spread_pct), "end", "value");
      s += `<rect x="0" y="${c.y - row / 2}" width="${W}" height="${row}" fill="transparent" data-tip="${esc(`${c.label}: ${signed(c.d.spread_pct)} (${ci(c.d)})`)}"/>`;
    }
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Gap between positive and negative news by time window">${s}</svg>`;
    box.querySelectorAll("rect[data-tip]").forEach((r) => {
      r.addEventListener("pointermove", (e) => { const b = box.getBoundingClientRect(); tooltip(box, esc(r.dataset.tip), e.clientX - b.left, e.clientY - b.top); });
      r.addEventListener("pointerleave", () => { box.querySelector(".tip").hidden = true; });
    });
  }
  const MODEL_NAMES = { majority_class: "Largest class", vader_lexicon: "VADER word list", naive_bayes: "Naive Bayes", logistic_regression: "Logistic regression (used)", linear_svm: "Linear SVM" };
  function drawModels() {
    const box = $("models"), W = Math.max(box.clientWidth, 280), L = W > 500 ? 180 : 130, Rm = 48, row = 34;
    const H = R.models.length * row, X = (v) => L + v * (W - L - Rm);
    const s = R.models.map((d, i) => {
      const y = i * row + 8, w = X(d.test_macro_f1) - L, name = MODEL_NAMES[d.model] || d.model;
      return text(L - 10, y + 13, W > 500 ? name : name.replace(" (used)", "*").replace("Logistic regression", "Logistic reg."), "end") +
        `<path d="M${L} ${y}h${w - 4}a4 4 0 0 1 4 4v10a4 4 0 0 1-4 4H${L}z" fill="var(--pos)"/>` + text(L + w + 8, y + 13, f(d.test_macro_f1, 3), "start", "value");
    }).join("");
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Test macro-F1 for each model">${s}${line(L, 0, L, H, 'stroke="var(--ink2)"')}</svg>`;
  }

  table("spreadtable", [["Sample"], ["Window"], ["Gap", 1], ["95% interval", 1]], R.spreads.map((s) => [esc(s.variant), (WINDOWS.find((w) => w[0] === s.window) || [])[1], signed(s.spread_pct), `${f(s.ci_low_pct)} to ${f(s.ci_high_pct)}`]));
  table("types", [["Event"], ["Sentiment"], ["Cases", 1], ["Mean return", 1], ["Adjusted p", 1]], R.types.map((t) => [esc(nice(t.event_type)), dot(t.sentiment), num(t.n_events), signed(t.mean_pct) + "%", t.p_adj < 0.001 ? "&lt;0.001" : f(t.p_adj, 3)]));
  table("stream", [["Check"], ["Correct", 1], ["95% interval", 1]], R.stream.map((s) => [esc(s.check), `${s.correct} of ${s.n}`, `${pct(s.low, 1)} to ${pct(s.high, 1)}`]));
  table("modeltable", [["Model"], ["Cross-validation F1", 1], ["Test F1", 1], ["Test accuracy", 1]], R.models.map((d) => [esc(MODEL_NAMES[d.model] || d.model), f(d.cv_macro_f1, 3), f(d.test_macro_f1, 3), f(d.test_accuracy, 3)]));
  const order = m.confusion_matrix_order;
  table("confusion", [["True label ↓ / predicted →"], ...order.map((o) => [o, 1])], m.confusion_matrix.map((r, i) => {
    const total = r.reduce((a, b) => a + b, 0);
    return [order[i], ...r.map((v) => `${v} <small>(${pct(v / total)})</small>`)];
  }));
  table("ablations", [["Variant"], ["Macro-F1", 1], ["Spread across folds", 1]], R.ablations.map((a) => [esc(a.variant), f(a.cv_macro_f1, 3), "±" + f(a.cv_std, 3)]));

  // ---- navigation ----
  const ids = [...document.querySelectorAll("main section")].map((s) => s.id);
  function redraw() { if ($("impact").classList.contains("on")) { drawCurves(); drawSpread(); } if ($("quality").classList.contains("on")) drawModels(); }
  function show() {
    const id = ids.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
    ids.forEach((i) => $(i).classList.toggle("on", i === id));
    document.querySelectorAll("nav a").forEach((a) => (a.hash === "#" + id ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
    if (id === "try") loadModel();
    redraw(); window.scrollTo(0, 0);
  }
  $("curveset").addEventListener("change", drawCurves);
  $("variant").addEventListener("change", drawSpread);
  let timer; window.addEventListener("resize", () => { clearTimeout(timer); timer = setTimeout(redraw, 150); });
  window.addEventListener("hashchange", show);
  // On user.github.io/repo, link back to the repository.
  const host = location.hostname.match(/^([\w-]+)\.github\.io$/), repo = location.pathname.split("/")[1];
  if (host && repo) { $("repo").href = `https://github.com/${host[1]}/${repo}`; $("repo").hidden = false; }
  drawAlerts(); show();
})();
