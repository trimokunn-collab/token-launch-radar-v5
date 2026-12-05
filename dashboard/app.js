// Token Launch Radar v5 dashboard: recomputes the board from the packed
// coefficients in data.js and verifies its checksum against board.json.
// Scenario controls recompute farm economics live; ranks never move.
const D = window.RADAR;
const F = D.fit, O = D.oddsFit, K = D.kpi;
const DAY_MS = 86400000;
const ASOF_MS = Date.parse(D.asOf + 'T00:00:00Z');
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const sigmoid = (x) => 1 / (1 + Math.exp(-clamp(x, -30, 30)));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function money(n) {
  if (n >= 1e9) return '$' + (n / 1e9).toFixed(2) + 'B';
  if (n >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M';
  if (n >= 1e3) return '$' + (n / 1e3).toFixed(1) + 'k';
  return '$' + n.toFixed(2);
}
const full = (n) => '$' + Math.round(n).toLocaleString('en-US');
const pct1 = (x) => (x * 100).toFixed(1) + '%';
const mult2 = (x) => '×' + x.toFixed(2);

// Decode packed rows: [slug, name, catIdx, chainIdxs, tvl, chg*100,
// listedDays, watchlist, kin, famIdx, rankLo, rankHi, famPeerCount]
const rows = D.rows.map((r) => {
  const cat = D.cats[r[2]];
  const chains = r[3].map((i) => D.chains[i]);
  const g = r[5] === null ? 0 : clamp((r[5] / 100) / 100, -0.5, 0.5);
  const age = r[6] === null ? null : (ASOF_MS - r[6] * DAY_MS) / (365.25 * DAY_MS);
  return {
    slug: r[0], name: r[1], cat, catIdx: r[2], chains, chain0Idx: r[3][0], tvl: r[4], chg: r[5], listedDays: r[6],
    watch: r[7] === 1, kin: r[8] === 1, famIdx: r[9], rankLo: r[10], rankHi: r[11],
    famCount: r[12], growth: g, age, lnT: Math.log(r[4]),
  };
});

// Value model, mirrored from main.ts (coefficients packed x10000).
function multipleOf(r) {
  const t = r.lnT - F.center;
  const expo = F.b0 / 10000
    + (F.slope / 10000) * t
    + (F.quad / 10000) * (t * t)
    + (F.growthBeta / 10000) * (r.growth / F.gSd)
    + (D.catBeta[r.catIdx] || 0) / 10000;
  return Math.exp(expo);
}
// Odds model: logistic over [1, age, t, t^2, growth, family size] plus
// family and category effects.
function oddsParts(r) {
  const st = O.stats;
  const ageVal = r.age === null ? O.medAge : r.age;
  const zAge = (ageVal - st.ageMu) / st.ageSd;
  const t = r.lnT - st.center;
  const gz = (r.growth - st.gMu) / st.gSd;
  const fsRaw = Math.log(Math.max(1, r.famCount));
  const fsz = (fsRaw - st.fsMu) / st.fsSd;
  const bz = O.betaZ.map((v) => v / 10000);
  const parts = [
    ['intercept', bz[0]],
    ['age ' + ageVal.toFixed(1) + 'y', bz[1] * zAge],
    ['size curve', bz[2] * t + bz[3] * (t * t)],
    ['7-day growth', bz[4] * gz],
    ['family size (' + r.famCount + ' peers)', bz[5] * fsz],
    ['family effect', (O.famEff[r.famIdx] || 0) / 10000],
    ['category effect', (O.catEff[r.catIdx] || 0) / 10000],
  ];
  let eta = 0;
  for (const [, v] of parts) eta += v;
  return { eta, parts, fsRaw };
}
function oddsOf(r) { return sigmoid(oddsParts(r).eta); }

// Farm plans/economics mirrored from main.ts; templates: [core, second, swap].
const VAULT = ['Deposit the ticket into the main vault on {name} ({chain}) and leave the share token sitting in the wallet.',
  'Compound any vault rewards once mid-horizon instead of withdrawing them.', false];
const CURATED = ['Deposit the ticket into the flagship curated vault on {name} ({chain}); curated deposits are the activity these protocols snapshot.',
  'Leave the deposit untouched apart from one small top-up a week later.', false];
const PLAN_TEMPLATES = {
  Dexs: ['Swap half the ticket into the main pair on {name} and add both sides as liquidity; keep the LP receipt in the wallet.',
    'Make two small swaps a week apart so the wallet shows repeat use, not a single deposit.', true],
  Lending: ['Supply the full ticket as collateral on {name} and borrow a small stablecoin amount against it (under 20% LTV) to register both sides.',
    'Repay the borrow after a week and supply again, so the history shows a full cycle.', false],
  Yield: VAULT, 'Yield Aggregator': VAULT,
  'Risk Curators': CURATED, 'Onchain Capital Allocator': CURATED,
  RWA: ['Buy the tokenised asset on {name} with the ticket after its onboarding checks; hold it in the same wallet.',
    'Add a small second purchase a week later so the account shows repeat activity.', false],
  CDP: ['Mint the stablecoin on {name} against the ticket as collateral at a safe ratio (above 200% collateralisation).',
    'Hold the minted stablecoin in the wallet; do not sell it before the horizon ends.', false],
  Derivatives: ['Deposit margin on {name} and open a small hedged position (offsetting long and short legs) so volume accrues without directional risk.',
    'Close and reopen the hedge once a week to build a steady trading history.', false],
  'Prediction Market': ['Deposit the ticket on {name} and spread small positions across several liquid markets rather than one bet.',
    'Settle or roll positions weekly so the account stays active through the horizon.', false],
};
const PLAN_DEFAULT = ['Deposit the ticket into the main product on {name} ({chain}) and keep the position receipt in the wallet.',
  'Use the product a second time a week later (a small top-up) so the wallet shows repeat use.', false];
function farmPlanOf(r, ticket, weeks) {
  const chain = r.chains[0] || 'Ethereum';
  const gas = r.chain0Idx === undefined ? 0.5 : D.gasArr[r.chain0Idx];
  const t = PLAN_TEMPLATES[r.cat] || PLAN_DEFAULT;
  const y = D.yieldTable[r.catIdx];
  const where = D.yieldWheres[y[2]];
  const fill = (s) => s.replaceAll('{name}', r.name).replaceAll('{chain}', chain);
  const swapFee = t[2] ? 0.003 * (ticket / 2) : 0;
  const apyPct = (y[0] * 100).toFixed(1) + '%';
  const midWeek = Math.max(1, Math.round(weeks / 2));
  return [
    { text: `Open a fresh wallet on ${chain} and fund it with ${money(ticket)} plus gas from an exchange withdrawal; keep this wallet only for ${r.name}.`, fee: gas, hours: 0.4 },
    { text: fill(t[0]), fee: gas + swapFee, hours: 0.5 },
    { text: `Put the capital to work while it waits: ${where} earns an assumed ${apyPct} a year on ${y[1] === 1 ? 'the full ticket' : 'half the ticket'}, about ${money(ticket * y[0] * y[1] * (weeks / 52))} over ${weeks} weeks, netted into the $/h below.`, fee: gas, hours: 0.3 },
    { text: fill(t[1]), fee: gas, hours: 0.4 },
    { text: `Mid-horizon (week ${midWeek}): compound any rewards back into the position and rebalance once, so the wallet shows a living position, not a forgotten deposit.`, fee: gas, hours: 0.3 },
    { text: `Hold for ${weeks} weeks; check in weekly (about ten minutes), watch ${r.name}'s announcements for a snapshot or token date, and top up gas if the balance runs low.`, fee: 0, hours: 0.15 * weeks },
    { text: 'Pre-claim prep in the final week: re-check the eligibility page, confirm the wallet still holds the position receipt, and reserve gas for the claim transaction.', fee: 0, hours: 0.3 },
    { text: `At week ${weeks}, or on a token announcement: claim any airdrop, sell into the launch pool, and withdraw the principal back to the exchange.`, fee: gas * 2, hours: 0.5 },
  ];
}
function economicsOf(r, sc) {
  const plan = farmPlanOf(r, sc.ticket, sc.weeks);
  const fees = plan.reduce((a, s) => a + s.fee, 0);
  const hours = plan.reduce((a, s) => a + s.hours, 0);
  const drop = (sc.ticket / r.tvl) * sc.dropShare * r.ifIt * r.odds;
  const y = D.yieldTable[r.catIdx];
  const yieldUsd = sc.ticket * y[0] * y[1] * (sc.weeks / 52);
  const net = drop + yieldUsd - fees;
  const capitalCost = sc.ticket * D.scenario.capitalRate * (sc.weeks / 52);
  const perHour = (net - capitalCost) / hours;
  const verdict = perHour >= sc.bar ? 'FARM' : net > 0 ? 'MARGINAL' : 'SKIP';
  return { plan, fees, hours, drop, yieldUsd, net, capitalCost, perHour, verdict };
}

// Price every row and rank by implied value (slug breaks ties).
for (const r of rows) {
  r.multiple = multipleOf(r);
  r.odds = oddsOf(r);
  r.ifIt = r.tvl * r.multiple;
  r.implied = r.ifIt * r.odds;
  r.lo10 = r.implied * F.bands[0]; r.lo25 = r.implied * F.bands[1];
  r.hi75 = r.implied * F.bands[2]; r.hi90 = r.implied * F.bands[3];
}
const ranked = rows.slice().sort((a, b) => (b.implied - a.implied) || (a.slug < b.slug ? -1 : 1));
ranked.forEach((r, i) => { r.rank = i + 1; });
function fnv1aOf(s) {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, '0');
}
const myChecksum = fnv1aOf(ranked.map((r) => `${r.slug}:${r.rank}:${Math.round(r.implied)}`).join('|'));

const DEFAULT_SC = { ticket: D.scenario.ticketUsd, dropShare: D.scenario.dropShare, weeks: D.scenario.horizonWeeks, bar: D.scenario.farmBarPerHour };
let scenario = { ...DEFAULT_SC };
function applyScenario() {
  for (const r of rows) Object.assign(r, economicsOf(r, scenario));
}
applyScenario();

const el = (id) => document.getElementById(id);
const setText = (id, txt) => { el(id).textContent = txt; };

// Headline strip and header numbers from the packed measurements.
setText('h-ranked', K.ranked);
setText('h-asof', D.asOf);
setText('c-wfmiss', mult2(K.wfMiss));
setText('c-flat', mult2(K.flatWfMiss));
setText('c-loomiss', mult2(K.looMiss));
setText('c-fittokens', F.tokens);
setText('c-brier', K.brierWf.toFixed(3));
setText('c-brierbase', K.brierBaseWf.toFixed(3));
setText('c-cov', Math.round(K.cov90 * 100) + '%');
setText('c-kept', K.vKept + ' value terms and ' + K.oKept + ' odds terms');
{
  const fsRow = D.oTests.find((t) => t[0].includes('family size'));
  const catRow = D.oTests.find((t) => t[0].includes('category effect'));
  if (fsRow && catRow) setText('c-fs-wf', catRow[2].toFixed(3) + ' → ' + fsRow[2].toFixed(3));
  setText('c-fs-sub', D.subsetCheck.base.toFixed(3) + ' → ' + D.subsetCheck.withTerm.toFixed(3));
}
setText('f-tokens', F.tokens);
setText('f-mult100', mult2(F.multAt100M));
setText('f-catr', mult2(F.catRange[0]) + ' to ' + mult2(F.catRange[1]));
setText('f-peers', F.peers);
setText('f-record', F.peersRecord);
setText('f-bar', '$' + D.scenario.farmBarPerHour);
setText('f-watch', K.watchlist);

// KPI strip + integrity line.
{
  const farmNow = rows.filter((r) => r.verdict === 'FARM').length;
  el('kpis').innerHTML = [
    [K.ranked, 'pre-token ranked'], [K.watchlist + '/' + K.watchlist, 'watchlist covered'],
    [farmNow, 'FARM verdicts'], [money(K.totalImplied), 'total implied value'],
    [K.top10Kept.toFixed(1) + '/10', 'top-10 kept in bootstrap'], ['±' + K.medianShift, 'median rank shift'],
  ].map(([v, k]) => `<div class="kpi"><div class="v">${v}</div><div class="k">${k}</div></div>`).join('');
  const ok = myChecksum === K.checksum, integ = el('integrity');
  integ.className = 'integrity ' + (ok ? 'ok' : 'bad');
  integ.textContent = ok
    ? `✓ page recomputed all ${K.ranked} rows from the packed coefficients — checksum ${myChecksum} matches board.json`
    : `✗ recomputed checksum ${myChecksum} ≠ board.json (${K.checksum}) — treat this page as stale`;
}

// Lanes accounting.
el('lanes').innerHTML = '<tr><th>Lane</th><th>Protocols</th></tr>'
  + D.lanes.map(([lane, n]) => `<tr><td>${esc(lane)}</td><td>${n}</td></tr>`).join('')
  + `<tr><td><strong>snapshot total</strong></td><td><strong>${K.ledger}</strong></td></tr>`;

// Evidence tables: [name, test1, test2, acc1, acc2, kept, note]
function testTable(tests, h1, h2, fmt) {
  return `<tr><th>Candidate</th><th>${h1}</th><th>${h2}</th><th>Within ×3 / acc.</th><th>Verdict</th></tr>`
    + tests.map((t) => {
      const tag = t[6] === 'must not help' ? '<span class="tag ctl">control</span>'
        : t[5] === 1 ? '<span class="tag kept">kept</span>' : '<span class="tag dropped">not kept</span>';
      return `<tr class="${t[5] === 1 ? 'kept' : 'dropped'}"><td>${esc(t[0])}</td><td>${fmt(t[1])}</td><td>${fmt(t[2])}</td><td>${pct1(t[3])} / ${pct1(t[4])}</td><td>${tag}</td></tr>`;
    }).join('');
}
el('vtests').innerHTML = testTable(D.vTests, 'LOO miss', 'WF miss', (x) => '×' + x.toFixed(3));
el('otests').innerHTML = testTable(D.oTests, '10-fold Brier', 'WF Brier', (x) => x.toFixed(4));

// Coverage table.
{
  const c = D.coverage;
  el('coverage').innerHTML = '<tr><th>Band</th><th>Stated</th><th>LOO</th><th>Walk-forward</th><th>Expanding</th></tr>'
    + `<tr><td>P25–P75</td><td>50%</td><td>${pct1(c.loo25)}</td><td>${pct1(c.wf25)}</td><td>—</td></tr>`
    + `<tr><td>P10–P90</td><td>80%</td><td>${pct1(c.loo90)}</td><td>${pct1(c.wf90)}</td><td>${pct1(c.conf90)}</td></tr>`
    + `<tr><td>within ×3 of actual</td><td>—</td><td>${pct1(c.looIn3)}</td><td>${pct1(c.wfIn3)}</td><td>—</td></tr>`;
}
el('reading').textContent =
  `Walk-forward is the honest test for a radar: fit on older listings, score newer ones. `
  + `Value misses by ${mult2(K.wfMiss)} at the median walk-forward (${mult2(K.looMiss)} leave-one-out), `
  + `against ${mult2(K.flatWfMiss)} flat. Odds score ${K.brierWf.toFixed(3)} walk-forward vs ${K.brierBaseWf.toFixed(3)} `
  + `for the base rate. Family size is counted inside each training fold while validating, so its gain is not `
  + `leakage, and it holds on the ${D.subsetCheck.n} symbol-null peers most like the ranked targets `
  + `(${D.subsetCheck.base.toFixed(3)} → ${D.subsetCheck.withTerm.toFixed(3)}). Failed terms are printed, not hidden: `
  + `value age improves leave-one-out but worsens walk-forward; value chain count and odds age×size fail; `
  + `the shuffled-growth control does not help. The P10–P90 band states 80% and measured ${pct1(K.cov90)} `
  + `walk-forward, ${pct1(K.confCov90)} expanding-window. Bootstrap refits keep ${K.top10Kept.toFixed(1)} of the `
  + `top 10 in place on average; the median rank moves ${K.medianShift} places, hence the printed rank ranges.`;

// Board table with filters and sorting.
const catSel = el('fcat'), chainSel = el('fchain');
for (const c of D.cats) catSel.insertAdjacentHTML('beforeend', `<option>${esc(c)}</option>`);
for (const c of D.chains) chainSel.insertAdjacentHTML('beforeend', `<option>${esc(c)}</option>`);
let sortKey = 'rank', sortDir = 1, selectedSlug = null;
function visibleRows() {
  const q = el('q').value.trim().toLowerCase();
  const fc = catSel.value, fh = chainSel.value, fv = el('fverdict').value, fw = el('fwatch').checked;
  let out = ranked.filter((r) =>
    (!q || r.name.toLowerCase().includes(q) || r.slug.includes(q))
    && (!fc || r.cat === fc)
    && (!fh || r.chains.includes(fh))
    && (!fv || r.verdict === fv)
    && (!fw || r.watch));
  const key = { rank: (r) => r.rank, implied: (r) => -r.implied, odds: (r) => -r.odds, tvl: (r) => -r.tvl, perHour: (r) => -r.perHour, name: (r) => r.name }[sortKey];
  out = out.slice().sort((a, b) => {
    const ka = key(a), kb = key(b);
    return (ka < kb ? -1 : ka > kb ? 1 : a.rank - b.rank) * sortDir;
  });
  return out;
}
function renderBoard() {
  const vis = visibleRows();
  el('board-count').textContent = `Showing ${vis.length} of ${ranked.length} ranked protocols. Click a row for its breakdown and plan.`;
  el('board-body').innerHTML = vis.map((r) => `<tr data-slug="${esc(r.slug)}" class="${r.slug === selectedSlug ? 'sel' : ''}"><td>${r.rank}</td>`
    + `<td class="name">${r.watch ? '<span class="star">★</span> ' : ''}${esc(r.name)}<br><span class="slug">${esc(r.slug)} · ${esc(r.cat)}</span></td>`
    + `<td>${money(r.tvl)}</td><td>${mult2(r.multiple)}</td><td>${pct1(r.odds)}</td><td><strong>${money(r.implied)}</strong></td>`
    + `<td>${money(r.lo10)} – ${money(r.hi90)}</td><td>${r.rankLo}–${r.rankHi}</td><td>$${r.perHour.toFixed(0)}</td>`
    + `<td><span class="pill ${r.verdict}">${r.verdict}</span></td></tr>`).join('');
  for (const tr of el('board-body').querySelectorAll('tr')) {
    tr.addEventListener('click', () => { selectedSlug = tr.dataset.slug; renderBoard(); renderDetail(); });
  }
}
for (const th of document.querySelectorAll('#board th[data-k]')) {
  th.addEventListener('click', () => {
    const k = th.dataset.k;
    if (sortKey === k) sortDir *= -1; else { sortKey = k; sortDir = 1; }
    el('sort').value = ['rank', 'implied', 'odds', 'tvl', 'perHour'].includes(k) ? k : 'rank';
    renderBoard();
  });
}
el('sort').addEventListener('change', (e) => { sortKey = e.target.value; sortDir = 1; renderBoard(); });
for (const id of ['q', 'fcat', 'fchain', 'fverdict', 'fwatch']) el(id).addEventListener('input', renderBoard);

// Detail panel.
const catBetaVals = D.catBeta.filter((v) => v !== null).map((v) => v / 10000);
const meanCatBeta = catBetaVals.reduce((a, b) => a + b, 0) / catBetaVals.length;
function planHtml(r) {
  return '<ol class="plan">' + r.plan.map((s) =>
    `<li>${esc(s.text)}<br><span class="meta">fee $${s.fee.toFixed(2)} · ${s.hours.toFixed(2)} h</span></li>`).join('') + '</ol>';
}
function econHtml(r) {
  return `<div class="econ"><span>expected drop <b>${money(r.drop)}</b></span><span>yield <b>${money(r.yieldUsd)}</b></span>`
    + `<span>fees <b>$${r.fees.toFixed(2)}</b></span><span>capital cost <b>${money(r.capitalCost)}</b></span>`
    + `<span>net <b>${money(r.net)}</b></span><span>work <b>${r.hours.toFixed(1)} h</b></span><span><b>$${r.perHour.toFixed(2)}/h</b></span></div>`;
}
function renderDetail() {
  const box = el('detail');
  const r = ranked.find((x) => x.slug === selectedSlug);
  if (!r) { box.hidden = true; return; }
  const t = r.lnT - F.center;
  const sizeF = Math.exp((F.slope / 10000) * t + (F.quad / 10000) * (t * t));
  const catF = Math.exp((D.catBeta[r.catIdx] || 0) / 10000 - meanCatBeta);
  const growthF = Math.exp((F.growthBeta / 10000) * (r.growth / F.gSd));
  const baseF = Math.exp(F.b0 / 10000 + meanCatBeta);
  const op = oddsParts(r);
  const halfDrop = economicsOf(r, { ...scenario, dropShare: scenario.dropShare / 2 }).verdict;
  const longHorizon = economicsOf(r, { ...scenario, weeks: 26 }).verdict;
  box.hidden = false;
  const bar = (k, v) => `<div><span>${k}</span><span>${v}</span></div>`;
  box.innerHTML = `<h4>#${r.rank} ${esc(r.name)} ${r.watch ? '<span class="star">★ watchlist</span>' : ''} <span class="pill ${r.verdict}">${r.verdict}</span></h4>`
    + `<p class="small">${esc(r.slug)} · ${esc(r.cat)} · ${esc(r.chains.join(', '))} · TVL ${full(r.tvl)}`
    + (r.listedDays === null ? ' · listing date not in snapshot' : ' · listed ' + new Date(r.listedDays * DAY_MS).toISOString().slice(0, 10))
    + (r.kin ? ' · a same-stem family already has a token on record' : '') + '</p>'
    + '<div class="grid2"><div><h4>Why this value</h4><div class="bars">'
    + bar('TVL', full(r.tvl))
    + bar('× base multiple (curve centre)', mult2(baseF))
    + bar('× size curve at this TVL', mult2(sizeF))
    + bar('× category (' + esc(r.cat) + ')', mult2(catF))
    + bar('× 7-day growth (' + (r.chg === null ? 'not reported' : (r.chg / 100).toFixed(2) + '%') + ')', mult2(growthF))
    + bar('= multiple', mult2(r.multiple))
    + bar('if it launches', full(r.ifIt))
    + bar('× token odds', pct1(r.odds))
    + bar('<strong>implied value</strong>', '<strong>' + full(r.implied) + '</strong>')
    + bar('P25–P75 range', money(r.lo25) + ' – ' + money(r.hi75))
    + bar('P10–P90 range', money(r.lo10) + ' – ' + money(r.hi90))
    + bar('bootstrap rank range', r.rankLo + '–' + r.rankHi)
    + '</div></div><div><h4>Why these odds (log-odds contributions)</h4><div class="bars">'
    + op.parts.map(([k, v]) => bar(esc(k), (v >= 0 ? '+' : '') + v.toFixed(2))).join('')
    + bar('total log-odds', op.eta.toFixed(2))
    + bar('<strong>token odds</strong>', '<strong>' + pct1(r.odds) + '</strong>')
    + `</div><p class="small">Family size counts peers sharing this protocol's family key (${r.famCount} here); `
    + `its coefficient is ${O.famsizeCoef.v >= 0 ? '+' : ''}${O.famsizeCoef.v.toFixed(2)} ± ${O.famsizeCoef.se.toFixed(2)} per log-count unit (bootstrap SE).</p></div></div>`
    + `<h4 style="margin-top:16px">Farm plan — ${scenario.weeks} weeks, ${money(scenario.ticket)} ticket</h4>`
    + planHtml(r) + econHtml(r)
    + `<p class="small">Sensitivity: at half the drop share this row reads <strong>${halfDrop}</strong>; at 26 weeks, `
    + `<strong>${longHorizon}</strong>. Board-wide FARM counts: ${K.farmCount} shipped scenario, ${K.halfDropFarm} at half drop share, ${K.longFarm} at 26 weeks.</p>`;
  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Top farm plans.
function renderFarmPlans() {
  const top = ranked.filter((r) => r.verdict === 'FARM').slice(0, 5);
  el('farmplans').innerHTML = top.length ? top.map((r) => `<div class="plan-card"><h4>#${r.rank} ${esc(r.name)} <span class="pill FARM">FARM</span></h4>`
    + `<p class="small">${esc(r.cat)} · ${esc(r.chains.join(', '))} · implied ${money(r.implied)} · odds ${pct1(r.odds)} · $${r.perHour.toFixed(2)}/h</p>`
    + planHtml(r) + econHtml(r) + '</div>').join('')
    : '<p class="small">No FARM rows under this scenario — lower the bar or raise the drop share.</p>';
}

// Scenario controls.
function readScenario() {
  scenario = {
    ticket: Math.max(1, Number(el('s-ticket').value) || DEFAULT_SC.ticket),
    dropShare: Math.max(0, (Number(el('s-drop').value) || 0) / 100),
    weeks: Math.max(1, Math.round(Number(el('s-weeks').value) || DEFAULT_SC.weeks)),
    bar: Math.max(0, Number(el('s-bar').value) || 0),
  };
  applyScenario();
  renderBoard(); renderDetail(); renderFarmPlans();
}
for (const id of ['s-ticket', 's-drop', 's-weeks', 's-bar']) el(id).addEventListener('input', readScenario);
el('s-reset').addEventListener('click', () => {
  el('s-ticket').value = DEFAULT_SC.ticket;
  el('s-drop').value = DEFAULT_SC.dropShare * 100;
  el('s-weeks').value = DEFAULT_SC.weeks;
  el('s-bar').value = DEFAULT_SC.bar;
  readScenario();
});

// Downloads.
function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name; a.click();
  URL.revokeObjectURL(a.href);
}
el('dl-csv').addEventListener('click', () => {
  const head = 'rank,slug,name,category,tvl_usd,multiple,odds,implied_value_usd,range_p10,range_p90,verdict,net_per_hour_usd\n';
  const body = ranked.map((r) => [r.rank, r.slug, JSON.stringify(r.name), JSON.stringify(r.cat), r.tvl,
    r.multiple.toFixed(4), r.odds.toFixed(4), Math.round(r.implied), Math.round(r.lo10), Math.round(r.hi90),
    r.verdict, r.perHour.toFixed(2)].join(',')).join('\n');
  download('token-radar-board.csv', head + body + '\n', 'text/csv');
});
el('dl-json').addEventListener('click', () => {
  download('token-radar-board.json', JSON.stringify({
    as_of: D.asOf, scenario, checksum: myChecksum,
    rows: ranked.map((r) => ({ rank: r.rank, slug: r.slug, name: r.name, implied_value_usd: Math.round(r.implied), odds: r.odds, verdict: r.verdict, farm_steps: r.plan.map((s) => s.text) })),
  }, null, 1), 'application/json');
});

// Scatter: traded tokens and the fitted size curve (points packed x10).
{
  const cv = el('scatter'), ctx = cv.getContext('2d'), W = cv.width, H = cv.height, pad = 34;
  const pts = [];
  for (let i = 0; i < D.scatter.length; i += 2) pts.push([D.scatter[i] / 10, D.scatter[i + 1] / 10]);
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs) - 0.3, x1 = Math.max(...xs) + 0.3, y0 = Math.min(...ys) - 0.3, y1 = Math.max(...ys) + 0.3;
  const X = (v) => pad + ((v - x0) / (x1 - x0)) * (W - pad - 8);
  const Y = (v) => H - pad - ((v - y0) / (y1 - y0)) * (H - pad - 8);
  ctx.strokeStyle = '#2a3d50'; ctx.fillStyle = '#6b8296'; ctx.font = '11px monospace';
  ctx.beginPath(); ctx.moveTo(pad, 6); ctx.lineTo(pad, H - pad); ctx.lineTo(W - 6, H - pad); ctx.stroke();
  ctx.fillText('ln TVL →', W - 70, H - 10);
  ctx.save(); ctx.translate(11, H / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('ln market cap', -34, 0); ctx.restore();
  ctx.strokeStyle = '#2ee6a8'; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i <= 60; i++) {
    const lnT = x0 + (i / 60) * (x1 - x0), t = lnT - F.center;
    const y = lnT + F.b0 / 10000 + (F.slope / 10000) * t + (F.quad / 10000) * (t * t);
    if (i === 0) ctx.moveTo(X(lnT), Y(y)); else ctx.lineTo(X(lnT), Y(y));
  }
  ctx.stroke();
  ctx.fillStyle = 'rgba(87,184,255,.75)';
  for (const [px, py] of pts) { ctx.beginPath(); ctx.arc(X(px), Y(py), 2.6, 0, 7); ctx.fill(); }
}

// Method + reproducibility text.
el('method').textContent =
  `Value: ridge regression of log(market cap / TVL) on a quadratic size curve, category effects and `
  + `7-day growth over the ${F.tokens} traded tokens (growth coefficient ${F.growthCoef >= 0 ? '+' : ''}${F.growthCoef.toFixed(2)} `
  + `± ${F.growthSe.toFixed(2)}). Odds: ridge logistic fit over ${F.peers} peers. Selection is by nested tests `
  + `with penalties re-tuned inside each fold. Ranges are conformal order statistics of walk-forward `
  + `residuals; rank ranges come from 80 bootstrap refits. Farm plans assume a ${money(D.scenario.ticketUsd)} `
  + `ticket over ${D.scenario.horizonWeeks} weeks capturing ${pct1(D.scenario.dropShare)} of implied value `
  + `pro-rata to TVL share, plus the stated category yield, minus per-step fees and a `
  + `${(D.scenario.capitalRate * 100).toFixed(0)}%/yr capital cost.`;
el('repro').textContent =
  `Deterministic build: same snapshot in, same board out. Board checksum ${K.checksum} `
  + `(FNV-1a over slug:rank:implied), recomputed live at the top of this page. Snapshot dated ${D.asOf}; `
  + `the program reads only that file and writes board.json, this dashboard and the dossier.`;

renderBoard();
renderFarmPlans();
window.__radarTest = {
  checksum: myChecksum,
  rows: ranked.map((r) => ({
    slug: r.slug, rank: r.rank, implied: r.implied, odds: r.odds, multiple: r.multiple,
    verdict: r.verdict, perHour: r.perHour, yieldUsd: r.yieldUsd, fees: r.fees, hours: r.hours,
    drop: r.drop, net: r.net, steps: r.plan.map((s) => s.text),
  })),
};
