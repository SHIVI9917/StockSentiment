/* Browser port of src/nlp.py and the scikit-learn TF-IDF + logistic regression model.
   tests/web_parity.js checks that it gives the same answers as Python. */
(function (root) {
  "use strict";
  const W = "[\\p{L}\\p{N}_]";
  const BOUNDARY = `(?:(?<=${W})(?!${W})|(?<!${W})(?=${W}))`;

  // Python's \b, \w and \d understand all alphabets; JavaScript's do not, so translate.
  const py = (src, flags) => new RegExp(
    src.replace(/\\b/g, () => BOUNDARY).replace(/\\w/g, () => W).replace(/\\d/g, () => "\\p{Nd}"),
    flags);
  const escape = (s) => s.replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&");

  function create(M) {
    const alias = new Map(), info = new Map();
    for (const [symbol, name, sector, aliases] of M.companies) {
      info.set(symbol, { name, sector });
      for (const a of aliases) alias.set(a, symbol);
    }
    const terms = [...alias.keys(), ...M.blockers].sort((a, b) => b.length - a.length);
    const companyRe = new RegExp(
      `(?<![\\p{L}\\p{N}_&])(${terms.map(escape).join("|")})(?![\\p{L}\\p{N}_&])`, "gu");
    const eventRes = Object.entries(M.events).map(([k, v]) => [k, py(v, "iu")]);
    const price = Object.fromEntries(Object.entries(M.price).map(([k, v]) => [k, py(v, "iu")]));
    const wrapRe = py(M.wrap, "iu");

    const offsets = { word: 0, char: M.word.terms.length };
    const vocab = {};
    for (const part of ["word", "char"]) vocab[part] = new Map(M[part].terms.map((t, i) => [t, i]));

    // JavaScript counts the invisible U+FEFF as a space and Python does not.
    const SPACE = /[^\S\uFEFF]+/g;
    const clean = (t) => String(t).replace(/[\u2018\u2019]/g, "'").replace(SPACE, " ").replace(/^ | $/g, "");
    const find = (text) => {
      const found = new Map();
      for (const m of text.matchAll(companyRe)) {
        const s = alias.get(m[1]);
        if (s && !found.has(s)) found.set(s, { symbol: s, matched: m[1], ...info.get(s) });
      }
      return [...found.values()];
    };
    const mask = (text) => text.replace(companyRe, (m) => (alias.has(m) ? "company" : m));

    function wordGrams(text) {
      const tok = text.toLowerCase().match(/[\p{L}\p{N}_]+|%/gu) || [];
      const out = tok.slice();
      for (let i = 0; i + 1 < tok.length; i++) out.push(tok[i] + " " + tok[i + 1]);
      return out;
    }
    function charGrams(text) {
      const out = [];
      for (const w of text.toLowerCase().split(SPACE).filter(Boolean)) {
        const c = Array.from(" " + w + " ");
        for (let n = 3; n <= 5; n++) {
          let at = 0;
          out.push(c.slice(0, n).join(""));
          while (at + n < c.length) { at++; out.push(c.slice(at, at + n).join("")); }
          if (at === 0) break; // a short word is counted only once
        }
      }
      return out;
    }
    // sublinear TF x IDF, then each block scaled to unit length
    function tfidf(part, grams) {
      const counts = new Map();
      for (const g of grams) {
        const i = vocab[part].get(g);
        if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1);
      }
      let norm = 0;
      const vec = [...counts].map(([i, c]) => {
        const v = (1 + Math.log(c)) * M[part].idf[i];
        norm += v * v;
        return [i, v];
      });
      norm = Math.sqrt(norm) || 1;
      return vec.map(([i, v]) => ({ index: offsets[part] + i, value: v / norm, term: M[part].terms[i], part }));
    }

    function predict(raw) {
      const text = clean(raw), masked = mask(text);
      const x = [...tfidf("word", wordGrams(masked)), ...tfidf("char", charGrams(masked))];
      const scores = M.coef.map((row, k) =>
        x.reduce((s, f) => s + row[f.index] * f.value, M.intercept[k]) * M.beta);
      const top = Math.max(...scores), exp = scores.map((s) => Math.exp(s - top));
      const total = exp.reduce((a, b) => a + b, 0), proba = exp.map((e) => e / total);
      const best = proba.indexOf(Math.max(...proba));
      const phrases = x.filter((f) => f.part === "word")
        .map((f) => ({ phrase: f.term, weight: f.value * M.coef[best][f.index] }))
        .filter((f) => f.weight > 0).sort((a, b) => b.weight - a.weight).slice(0, 6);
      const priceMove = price.share.test(text)
        || (price.because.test(text) && !price.business.test(text))
        || (price.pct.test(text) && !price.business.test(text));
      return {
        text, masked, classes: M.classes, proba, label: M.classes[best], confidence: proba[best],
        phrases, knownFeatures: x.length, companies: find(text),
        events: eventRes.filter(([, r]) => r.test(text)).map(([k]) => k),
        priceMove, marketWrap: wrapRe.test(text),
      };
    }
    return { predict };
  }
  root.NewsNLP = { create };
  if (typeof module !== "undefined") module.exports = { create };
})(typeof window !== "undefined" ? window : globalThis);
