// Compare the browser code with Python. Usage: node tests/web_parity.js expected.json
const fs = require("fs"), path = require("path");
global.window = {};
require(path.join(__dirname, "../docs/data/model.js"));
const nlp = require(path.join(__dirname, "../docs/assets/nlp.js")).create(window.MODEL);
const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const same = (a, b) => JSON.stringify([...a].sort()) === JSON.stringify([...b].sort());
let maxDiff = 0; const bad = { label: 0, companies: 0, events: 0, price: 0, wrap: 0 }, shown = [];
for (const c of cases) {
  const r = nlp.predict(c.headline);
  c.proba.forEach((p, i) => (maxDiff = Math.max(maxDiff, Math.abs(p - r.proba[i]))));
  const miss = [];
  if (r.label !== c.label) miss.push("label");
  if (!same(r.companies.map((x) => x.symbol), c.companies)) miss.push("companies");
  if (!same(r.events, c.events)) miss.push("events");
  if (r.priceMove !== c.price) miss.push("price");
  if (r.marketWrap !== c.wrap) miss.push("wrap");
  miss.forEach((m) => bad[m]++);
  if (miss.length && shown.length < 5) shown.push([c.headline, miss]);
}
console.log({ cases: cases.length, maxProbabilityDifference: maxDiff, mismatches: bad });
if (shown.length) console.log(shown);
process.exit(Object.values(bad).some(Boolean) || maxDiff > 1e-3 ? 1 : 0);
