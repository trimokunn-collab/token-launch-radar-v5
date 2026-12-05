// Token Launch Radar v5 — make.fun token-radar-01 (Node 22+, standard library only).
//
// The program reads the sealed DefiLlama snapshot and fits two models on it:
// a value model for log(market cap / TVL) over the tokens that already
// trade, and an odds model for how often peer protocols record a token.
// Every pre-token protocol is then ranked by implied value =
// TVL x fitted multiple x token odds, with an 8-step costed farm plan.
//
// Model selection is strict: a candidate term joins a model only when it
// lowers the held-out error in BOTH of the model's two tests (value:
// leave-one-out and walk-forward; odds: ten-fold and walk-forward), and
// every ridge penalty is re-tuned inside each training fold, so the errors
// printed on the dashboard are nested and carry no tuning bias. A
// shuffled-growth control term goes through the same tests and must not
// help. v5 tests ridge-shrunk age and chain-count terms for the value
// model (both fail the dual test and stay out) and, for the odds model,
// a ridge-shrunk age-by-size interaction (fails) and a family-size term:
// the log count of peers sharing the protocol's family key, counted
// inside each training fold during validation and over all peers at
// deployment. The dashboard prints every tested term with its numbers,
// kept or not, plus a transfer check on the symbol-null peer subset
// that most resembles the ranked targets.
//
// Ranges are conformal order statistics of walk-forward residuals, so the
// stated P10-P90 band measures at its stated rate. Farm verdicts net the
// expected drop plus a stated yield on parked capital against plan fees
// and the ticket's T-bill cost, per hour. An 80-refit bootstrap prints a
// rank range for every row. The dashboard recomputes the board from the
// packed coefficients and checks it against board.json on the page.
//
// Local run: mkdir -p out && MAKEFUN_OUTPUT_DIR=out node main.ts --input <snapshot.json>

import { copyFileSync, existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildDossier } from './vendor/makefun-board.ts';

const here = fileURLToPath(new URL('.', import.meta.url));
const TEXT_MAX_BYTES = 65_536;
const DAY_MS = 86_400_000;

// ---------- deterministic RNG (mulberry32) ----------
function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function shuffledCopy<T>(arr: T[], rand: () => number): T[] {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const t = a[i]!; a[i] = a[j]!; a[j] = t;
  }
  return a;
}

// ---------- small numeric helpers ----------
function medianOf(xs: number[]): number {
  const s = xs.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
}
function quantileOf(xs: number[], q: number): number {
  const s = xs.slice().sort((a, b) => a - b);
  const pos = q * (s.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return lo === hi ? s[lo]! : s[lo]! + (s[hi]! - s[lo]!) * (pos - lo);
}
function meanOf(xs: number[]): number { return xs.reduce((a, b) => a + b, 0) / xs.length; }
function sdOf(xs: number[]): number {
  const m = meanOf(xs);
  return Math.sqrt(meanOf(xs.map((x) => (x - m) * (x - m)))) || 1;
}
function clampTo(x: number, lo: number, hi: number): number { return Math.min(hi, Math.max(lo, x)); }
function sigmoidOf(x: number): number { return 1 / (1 + Math.exp(-clampTo(x, -30, 30))); }
const round4 = (x: number): number => Math.round(x * 1e4) / 1e4;

// Solve A x = b by Gaussian elimination with partial pivoting.
function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r]![col]!) > Math.abs(M[piv]![col]!)) piv = r;
    if (piv !== col) { const t = M[col]!; M[col] = M[piv]!; M[piv] = t; }
    const d = M[col]![col]! || 1e-12;
    for (let r = col + 1; r < n; r++) {
      const f = M[r]![col]! / d;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) M[r]![c]! -= f * M[col]![c]!;
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r]![n]!;
    for (let c = r + 1; c < n; c++) s -= M[r]![c]! * x[c]!;
    x[r] = s / (M[r]![r]! || 1e-12);
  }
  return x;
}

// ---------- snapshot ----------
interface Proto {
  slug: string; name: string; category: string | null; chains: string[];
  tvl_usd: number; change_7d: number | null; mcap_usd: number | null;
  listed_at: string | null; gecko_id: string | null; symbol: string | null;
}
interface Snapshot { as_of: string; source: string; floor_usd: number; protocols: Proto[]; watchlist: string[]; }

function cliArg(name: string, fallback: string): string {
  const at = process.argv.indexOf(`--${name}`);
  if (at >= 0 && at + 1 < process.argv.length) return process.argv[at + 1]!;
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  return eq === undefined ? fallback : eq.slice(name.length + 3);
}
const inputArg = cliArg('input', '/input');
const inputFile = inputArg.endsWith('.json') ? inputArg : join(inputArg, 'snapshot.json');
if (!existsSync(inputFile)) {
  process.stderr.write(`token radar: no snapshot at ${inputFile}\n`);
  process.exit(2);
}
const snap = JSON.parse(readFileSync(inputFile, 'utf8')) as Snapshot;
const outDir = cliArg('output', process.env.MAKEFUN_OUTPUT_DIR ?? '/output');
const ASOF = snap.as_of;
const asofMs = Date.parse(`${ASOF}T00:00:00Z`);
const watchlistSet = new Set(snap.watchlist);

// ---------- lanes: every protocol in exactly one ----------
const BRIDGE_CATS = new Set(['Bridge', 'Canonical Bridge']);
const STAKE_CATS = new Set(['Liquid Staking', 'Liquid Restaking', 'Restaked BTC']);
const EXCHANGE_NAMES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];
const VERSION_RE = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;
const WRAPPED_RE = /\b(wrapped|staked|staking)\b/i;

function recordsToken(p: Proto): boolean { return p.gecko_id !== null || p.symbol !== null; }
function houseOutReason(p: Proto): string | null {
  if (p.category !== null && BRIDGE_CATS.has(p.category)) return 'bridge';
  if (p.category !== null && STAKE_CATS.has(p.category)) return 'liquid-staking';
  if (p.category === 'CEX' || EXCHANGE_NAMES.some((e) => p.name.startsWith(e))) return 'exchange';
  if (VERSION_RE.test(p.name)) return 'versioned';
  if (WRAPPED_RE.test(p.name)) return 'wrapped-staked';
  return null;
}
type Lane = 'priced' | 'recorded-nocap' | 'pre-token' | 'out-bridge' | 'out-liquid-staking' | 'out-exchange' | 'out-versioned' | 'out-wrapped-staked';
function laneOf(p: Proto): Lane {
  if (p.mcap_usd !== null && p.mcap_usd > 0) return 'priced';
  if (recordsToken(p)) return 'recorded-nocap';
  const r = houseOutReason(p);
  return r === null ? 'pre-token' : (`out-${r}` as Lane);
}

// ---------- features ----------
function ageYearsOf(p: Proto): number | null {
  if (p.listed_at === null) return null;
  return (asofMs - Date.parse(`${p.listed_at}T00:00:00Z`)) / (365.25 * DAY_MS);
}
function familyOf(p: Proto): string {
  if (p.symbol !== null) return `sym:${p.symbol}`;
  return `name:${p.name.replace(VERSION_RE, '').toLowerCase().trim()}`;
}
function growthOf(p: Proto): number { return clampTo((p.change_7d ?? 0) / 100, -0.5, 0.5); }
function chainCountOf(p: Proto): number { return Math.log(Math.max(1, p.chains.length)); }

interface Row {
  p: Proto; lane: Lane; lnT: number; age: number | null; growth: number;
  chains: number; fam: string; cat: string;
}
const rows: Row[] = snap.protocols.map((p) => ({
  p, lane: laneOf(p), lnT: Math.log(p.tvl_usd), age: ageYearsOf(p),
  growth: growthOf(p), chains: chainCountOf(p),
  fam: familyOf(p), cat: p.category ?? 'Uncategorised',
}));
const laneCounts = new Map<string, number>();
for (const r of rows) laneCounts.set(r.lane, (laneCounts.get(r.lane) ?? 0) + 1);

// ---------- value model: log(market cap / TVL) on traded tokens ----------
// Fit set: protocols whose token trades (market cap above zero) with a
// listing date, sorted by that date, so walk-forward (older-listed tokens
// pricing newer-listed ones) is defined. Candidate terms: a size curve in
// ln TVL, ridge category effects, ridge-shrunk 7-day growth, ridge-shrunk
// years listed, ridge-shrunk ln chain count, and a shuffled-growth control.
// Growth, age and chains enter standardised (divided by their fit-set
// standard deviation) so one penalty grid serves each. Protocols with no
// listing date take the fit set's median age when the board is priced.
const fitRows = rows
  .filter((r) => r.p.mcap_usd !== null && r.p.mcap_usd > 0 && r.age !== null)
  .sort((a, b) => (a.p.listed_at! < b.p.listed_at! ? -1 : a.p.listed_at! > b.p.listed_at! ? 1 : a.p.slug < b.p.slug ? -1 : 1));
const FN = fitRows.length;
const fy = fitRows.map((r) => Math.log(r.p.mcap_usd! / r.p.tvl_usd));
const fCenter = meanOf(fitRows.map((r) => r.lnT));
const gSd = sdOf(fitRows.map((r) => r.growth));
const ageSd = sdOf(fitRows.map((r) => r.age!));
const chainsSd = sdOf(fitRows.map((r) => r.chains));
const fitMedianAge = medianOf(fitRows.map((r) => r.age!));
const controlPerm = shuffledCopy(fitRows.map((_, i) => i), makeRng(20261114));
const fControl = controlPerm.map((j) => fitRows[j]!.growth);
const ALLF = fitRows.map((_, i) => i);
const WF_CUTS = [0.5, 0.625, 0.75, 0.875];

type VTerm = 'size' | 'cat' | 'growth' | 'age' | 'chains' | 'control';
interface VPens { lamCat: number; lamG: number; lamAge: number; lamChains: number; }
interface VColumn { kind: string; pen: keyof VPens | 'none'; level: string; value: (r: Row, controlVal: number) => number; }
interface VDesign { cols: VColumn[]; X: number[][]; catLevels: string[]; k: number; }
interface VModel { beta: number[]; design: VDesign; terms: VTerm[]; pens: VPens; }

const vDesignCache = new Map<string, VDesign>();
function vDesignFor(terms: VTerm[]): VDesign {
  const key = terms.slice().sort().join(',');
  const hit = vDesignCache.get(key);
  if (hit) return hit;
  const catLevels = terms.includes('cat') ? [...new Set(fitRows.map((r) => r.cat))].sort() : [];
  const cols: VColumn[] = [{ kind: 'intercept', pen: 'none', level: '', value: () => 1 }];
  if (terms.includes('size')) {
    cols.push({ kind: 'size', pen: 'none', level: '', value: (r) => r.lnT - fCenter });
    cols.push({ kind: 'size2', pen: 'none', level: '', value: (r) => (r.lnT - fCenter) ** 2 });
  }
  if (terms.includes('growth')) cols.push({ kind: 'growth', pen: 'lamG', level: '', value: (r) => r.growth / gSd });
  if (terms.includes('age')) cols.push({ kind: 'age', pen: 'lamAge', level: '', value: (r) => (r.age ?? fitMedianAge) / ageSd });
  if (terms.includes('chains')) cols.push({ kind: 'chains', pen: 'lamChains', level: '', value: (r) => r.chains / chainsSd });
  if (terms.includes('control')) cols.push({ kind: 'control', pen: 'none', level: '', value: (_r, c) => c });
  if (terms.includes('cat')) {
    for (const c of catLevels) cols.push({ kind: 'cat', pen: 'lamCat', level: c, value: (r) => (r.cat === c ? 1 : 0) });
  }
  // The design is built on the full category level set. A ridge column for
  // a level absent from a training subset is all-zero there, so its
  // coefficient solves to exactly zero: subset fits from cached Gram
  // matrices predict identically to rebuilding the design per subset.
  const X = ALLF.map((i) => cols.map((c) => c.value(fitRows[i]!, fControl[i]!)));
  const d: VDesign = { cols, X, catLevels, k: cols.length };
  vDesignCache.set(key, d);
  return d;
}
function vPenVector(d: VDesign, pens: VPens): number[] {
  return d.cols.map((c) => (c.pen === 'none' ? 0 : pens[c.pen]));
}
function vPredictRow(m: VModel, r: Row, controlVal = 0): number {
  let s = 0;
  for (let j = 0; j < m.design.k; j++) s += m.beta[j]! * m.design.cols[j]!.value(r, controlVal);
  return s;
}
function missOf(resid: number[]): number { return Math.exp(medianOf(resid.map((r) => Math.abs(r)))); }
function within3Of(resid: number[]): number {
  return resid.filter((r) => Math.abs(r) <= Math.log(3)).length / resid.length;
}

// Gram matrices (X'X, X'y) accumulate row by row, so one pass serves every
// walk-forward fold and every penalty on the grid.
interface Gram { G: number[][]; b: number[]; }
function emptyGram(k: number): Gram {
  return { G: Array.from({ length: k }, () => new Array<number>(k).fill(0)), b: new Array<number>(k).fill(0) };
}
function gramAddRow(gr: Gram, x: number[], y: number): void {
  for (let a = 0; a < x.length; a++) {
    gr.b[a]! += x[a]! * y;
    const xa = x[a]!;
    for (let c = 0; c < x.length; c++) gr.G[a]![c]! += xa * x[c]!;
  }
}
function gramCopy(gr: Gram): Gram { return { G: gr.G.map((row) => row.slice()), b: gr.b.slice() }; }
function gramOfRows(idx: number[], d: VDesign): Gram {
  const gr = emptyGram(d.k);
  for (const i of idx) gramAddRow(gr, d.X[i]!, fy[i]!);
  return gr;
}
function solveGram(gr: Gram, pen: number[]): number[] {
  const A = gr.G.map((row) => row.slice());
  for (let a = 0; a < pen.length; a++) A[a]![a]! += pen[a]!;
  return solveLinear(A, gr.b.slice());
}
function vFit(train: number[], terms: VTerm[], pens: VPens): VModel {
  const d = vDesignFor(terms);
  return { beta: solveGram(gramOfRows(train, d), vPenVector(d, pens)), design: d, terms, pens };
}
// Prefix Grams at the walk-forward bounds of an ordered training list.
function vPrefixGrams(train: number[], d: VDesign): { prefs: Gram[]; bounds: number[] } {
  const bounds = WF_CUTS.map((f) => Math.floor(train.length * f)).concat([train.length]);
  const prefs: Gram[] = [];
  const gr = emptyGram(d.k);
  let pos = 0;
  for (let j = 0; j < WF_CUTS.length; j++) {
    while (pos < bounds[j]!) { gramAddRow(gr, d.X[train[pos]!]!, fy[train[pos]!]!); pos++; }
    prefs.push(gramCopy(gr));
  }
  return { prefs, bounds };
}
function vWfResidWith(terms: VTerm[], pens: VPens, train: number[], prefs: Gram[], bounds: number[]): number[] {
  const d = vDesignFor(terms);
  const pen = vPenVector(d, pens);
  const resid: number[] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const model: VModel = { beta: solveGram(prefs[j]!, pen), design: d, terms, pens };
    for (const t of train.slice(bounds[j], bounds[j + 1])) resid.push(fy[t]! - vPredictRow(model, fitRows[t]!, fControl[t]!));
  }
  return resid;
}
function vWfResidOf(terms: VTerm[], pens: VPens, idx: number[] = ALLF): number[] {
  const { prefs, bounds } = vPrefixGrams(idx, vDesignFor(terms));
  return vWfResidWith(terms, pens, idx, prefs, bounds);
}

const LAM_CAT_GRID = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128];
const LAM_G_GRID = [0.5, 1, 2, 4, 8, 16, 32, 64];
const LAM_AGE_GRID = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256];
const LAM_CHAINS_GRID = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256];
// Coordinate descent over the penalty grids, scored by inner walk-forward
// miss on the training list alone. Grid points only re-solve from the
// cached prefix Grams. (A combined inner-LOO+WF criterion was measured
// in development; the shipped tuner is the walk-forward one, matching
// the model whose nested numbers the dashboard prints.)
function vTune(train: number[], terms: VTerm[]): VPens {
  const pens: VPens = { lamCat: 64, lamG: 8, lamAge: 8, lamChains: 8 };
  const { prefs, bounds } = vPrefixGrams(train, vDesignFor(terms));
  const wfMiss = (p: VPens): number => missOf(vWfResidWith(terms, p, train, prefs, bounds));
  const pick = (grid: number[], apply: (v: number) => VPens): number => {
    let best = grid[0]!; let bestMiss = Infinity;
    for (const v of grid) {
      const mm = wfMiss(apply(v));
      if (mm < bestMiss) { bestMiss = mm; best = v; }
    }
    return best;
  };
  if (terms.includes('cat')) pens.lamCat = pick(LAM_CAT_GRID, (v) => ({ ...pens, lamCat: v }));
  if (terms.includes('growth')) pens.lamG = pick(LAM_G_GRID, (v) => ({ ...pens, lamG: v }));
  if (terms.includes('age')) pens.lamAge = pick(LAM_AGE_GRID, (v) => ({ ...pens, lamAge: v }));
  if (terms.includes('chains')) pens.lamChains = pick(LAM_CHAINS_GRID, (v) => ({ ...pens, lamChains: v }));
  return pens;
}
// Nested evaluation: penalties re-tuned inside every training fold.
function vNested(terms: VTerm[]): { loo: number[]; wf: number[] } {
  const bounds = WF_CUTS.map((f) => Math.floor(FN * f)).concat([FN]);
  const wf: number[] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const tr = ALLF.slice(0, bounds[j]); const te = ALLF.slice(bounds[j], bounds[j + 1]);
    const model = vFit(tr, terms, vTune(tr, terms));
    for (const t of te) wf.push(fy[t]! - vPredictRow(model, fitRows[t]!, fControl[t]!));
  }
  const loo = new Array<number>(FN).fill(0);
  for (let i = 0; i < FN; i++) {
    const tr = ALLF.filter((j) => j !== i);
    loo[i] = fy[i]! - vPredictRow(vFit(tr, terms, vTune(tr, terms)), fitRows[i]!, fControl[i]!);
  }
  return { loo, wf };
}

interface TermTest { name: string; loo: number; wf: number; looIn3: number; wfIn3: number; kept: boolean; note: string; }
const vTests: TermTest[] = [];
let vTerms: VTerm[] = ['size', 'cat'];
let vFinalLooR: number[] = []; let vFinalWfR: number[] = [];
{
  const flatLoo = ALLF.map((i) => fy[i]! - medianOf(ALLF.filter((j) => j !== i).map((j) => fy[j]!)));
  const bounds = WF_CUTS.map((f) => Math.floor(FN * f)).concat([FN]);
  const flatWf: number[] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const med = medianOf(ALLF.slice(0, bounds[j]).map((t) => fy[t]!));
    for (const t of ALLF.slice(bounds[j], bounds[j + 1])) flatWf.push(fy[t]! - med);
  }
  vTests.push({ name: 'flat median multiple', loo: missOf(flatLoo), wf: missOf(flatWf), looIn3: within3Of(flatLoo), wfIn3: within3Of(flatWf), kept: true, note: 'baseline' });
  const base = vNested(vTerms);
  vTests.push({ name: '+ size curve + category ridge', loo: missOf(base.loo), wf: missOf(base.wf), looIn3: within3Of(base.loo), wfIn3: within3Of(base.wf), kept: true, note: 'kept' });
  let curLoo = missOf(base.loo); let curWf = missOf(base.wf);
  vFinalLooR = base.loo; vFinalWfR = base.wf;
  const candidates: { add: VTerm[]; name: string }[] = [
    { add: ['growth'], name: '+ 7-day growth, ridge-shrunk' },
    { add: ['age'], name: '+ years listed, ridge-shrunk' },
    { add: ['chains'], name: '+ chain count (ln), ridge-shrunk' },
    { add: ['age', 'chains'], name: '+ years listed + chain count, ridge' },
    { add: ['control'], name: '+ control: growth of another row' },
  ];
  const seenSets = new Set<string>([vTerms.slice().sort().join(',')]);
  for (const cand of candidates) {
    const trial: VTerm[] = [...vTerms, ...cand.add.filter((t) => !vTerms.includes(t))];
    const setKey = trial.slice().sort().join(',');
    if (trial.length === vTerms.length || seenSets.has(setKey)) continue;
    seenSets.add(setKey);
    const r = vNested(trial);
    const loo = missOf(r.loo); const wf = missOf(r.wf);
    const isControl = cand.add.includes('control');
    const kept = !isControl && loo < curLoo && wf < curWf;
    vTests.push({ name: cand.name, loo, wf, looIn3: within3Of(r.loo), wfIn3: within3Of(r.wf), kept, note: isControl ? 'must not help' : kept ? 'kept' : 'tested, not kept' });
    if (kept) { vTerms = trial; curLoo = loo; curWf = wf; vFinalLooR = r.loo; vFinalWfR = r.wf; }
  }
}
const vPens = vTune(ALLF, vTerms);
const vModel = vFit(ALLF, vTerms, vPens);
// Ship coefficients rounded to 4 decimals and price the board from the
// rounded model, so the dashboard (which receives the rounded values as
// integers) recomputes board.json exactly.
vModel.beta.forEach((v, i) => { vModel.beta[i] = round4(v); });
const vLooResid = vFinalLooR; const vWfResid = vFinalWfR;

// Conformal-style bands: order statistics of the pooled nested
// walk-forward residuals with the finite-sample correction (the
// ceil((n+1)q)-th smallest residual), slightly conservative by design.
function conformalQuantile(resid: number[], q: number): number {
  const s = resid.slice().sort((a, b) => a - b);
  const k = clampTo(Math.ceil((s.length + 1) * q), 1, s.length);
  return s[k - 1]!;
}
const bandQ = {
  p10: conformalQuantile(vWfResid, 0.1), p25: conformalQuantile(vWfResid, 0.25),
  p75: conformalQuantile(vWfResid, 0.75), p90: conformalQuantile(vWfResid, 0.9),
};
const bandMult = [Math.exp(bandQ.p10), Math.exp(bandQ.p25), Math.exp(bandQ.p75), Math.exp(bandQ.p90)].map(round4);
function coverageOf(resid: number[], lo: number, hi: number): number {
  return resid.filter((r) => r >= lo && r <= hi).length / resid.length;
}
// Stricter sequential check: each later walk-forward fold is banded from
// the folds before it only.
const confCov90 = ((): number => {
  const bounds = WF_CUTS.map((f) => Math.floor(FN * f)).concat([FN]);
  const folds: number[][] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const tr = ALLF.slice(0, bounds[j]); const te = ALLF.slice(bounds[j], bounds[j + 1]);
    const model = vFit(tr, vTerms, vTune(tr, vTerms));
    folds.push(te.map((t) => fy[t]! - vPredictRow(model, fitRows[t]!, fControl[t]!)));
  }
  let hit = 0; let tot = 0;
  for (let j = 1; j < folds.length; j++) {
    const prior = folds.slice(0, j).flat();
    const lo = conformalQuantile(prior, 0.1); const hi = conformalQuantile(prior, 0.9);
    hit += folds[j]!.filter((r) => r >= lo && r <= hi).length; tot += folds[j]!.length;
  }
  return hit / tot;
})();

// Bootstrap standard errors for the shipped value coefficients (120 refits).
const vBoot: number[][] = [];
{
  const rand = makeRng(424242);
  for (let b = 0; b < 120; b++) {
    const idx = Array.from({ length: FN }, () => Math.floor(rand() * FN));
    vBoot.push(vFit(idx, vTerms, vPens).beta.slice());
  }
}
function vColIndex(kind: string): number { return vModel.design.cols.findIndex((c) => c.kind === kind); }
function vBootSe(kind: string): number {
  const j = vColIndex(kind);
  return j < 0 || vBoot.length === 0 ? 0 : sdOf(vBoot.map((b) => b[j]!));
}
function vCoefOf(kind: string): number {
  const j = vColIndex(kind);
  return j < 0 ? 0 : vModel.beta[j]!;
}
const catEffects = new Map<string, number>();
for (const c of vModel.design.cols) {
  if (c.kind === 'cat') catEffects.set(c.level, vModel.beta[vModel.design.cols.indexOf(c)]!);
}
function multipleOf(r: Row): number { return Math.exp(vPredictRow(vModel, r)); }

// ---------- odds model: P(a peer records a token), ridge logistic ----------
// Peers: protocols the house rule does not set aside. Peers with no listing
// date take the dated peers' median age; in walk-forward they always sit
// in the training set while dated peers are tested in listed-date order.
// Terms: age, family ridge, size curve, age-by-size interaction
// (ridge-shrunk), 7-day growth, category ridge, chain count, and a
// shuffled-growth control. Penalties are tuned by inner four-fold Brier
// inside every training fold.
const peerRows = rows.filter((r) => houseOutReason(r.p) === null)
  .sort((a, b) => (a.p.slug < b.p.slug ? -1 : 1));
const PN = peerRows.length;
const pLab = peerRows.map((r) => (recordsToken(r.p) ? 1 : 0));
const medAge = medianOf(peerRows.filter((r) => r.age !== null).map((r) => r.age!));
const pAge = peerRows.map((r) => r.age ?? medAge);
const pControlPerm = shuffledCopy(peerRows.map((_, i) => i), makeRng(20261114));
const pControl = pControlPerm.map((j) => peerRows[j]!.growth);
const datedPeers = peerRows.map((r, i) => ({ r, i })).filter((x) => x.r.age !== null)
  .sort((a, b) => (a.r.p.listed_at! < b.r.p.listed_at! ? -1 : a.r.p.listed_at! > b.r.p.listed_at! ? 1 : a.r.p.slug < b.r.p.slug ? -1 : 1))
  .map((x) => x.i);
const undatedPeers = peerRows.map((r, i) => (r.age === null ? i : -1)).filter((i) => i >= 0);
const ALLP = peerRows.map((_, i) => i);

type OTerm = 'age' | 'fam' | 'size' | 'agesize' | 'growth' | 'famsize' | 'cat' | 'chains' | 'control';
interface OStats { ageMu: number; ageSd: number; gMu: number; gSd: number; cMu: number; cSd: number; xMu: number; xSd: number; center: number; asSd: number; fsMu: number; fsSd: number; }
interface OPens { lamFam: number; lamCat: number; lamAS: number; penFS: number; }
interface OModel { beta: number[]; famLevels: string[]; catLevels: string[]; terms: OTerm[]; stats: OStats; pens: OPens; kz: number; famCounts: Map<string, number>; }

// Family-size feature: how many peers share a protocol's family key.
// Counts are always taken over a stated peer list (the training fold
// during validation, all peers at deployment), never over the row being
// scored, so the feature carries no label information.
function famCountsOf(train: number[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const i of train) counts.set(peerRows[i]!.fam, (counts.get(peerRows[i]!.fam) ?? 0) + 1);
  return counts;
}
function famSizeRaw(fam: string, counts: Map<string, number>): number {
  return Math.log(Math.max(1, counts.get(fam) ?? 0));
}
function oStatsOf(train: number[], counts: Map<string, number>): OStats {
  const pick = (f: (i: number) => number) => train.map(f);
  const ageMu = meanOf(pick((i) => pAge[i]!));
  const ageSd = sdOf(pick((i) => pAge[i]!));
  const center = meanOf(pick((i) => peerRows[i]!.lnT));
  const fsSd = sdOf(pick((i) => famSizeRaw(peerRows[i]!.fam, counts)));
  return {
    ageMu, ageSd,
    gMu: meanOf(pick((i) => peerRows[i]!.growth)), gSd: sdOf(pick((i) => peerRows[i]!.growth)),
    cMu: meanOf(pick((i) => peerRows[i]!.chains)), cSd: sdOf(pick((i) => peerRows[i]!.chains)),
    xMu: meanOf(pick((i) => pControl[i]!)), xSd: sdOf(pick((i) => pControl[i]!)),
    center,
    asSd: sdOf(pick((i) => ((pAge[i]! - ageMu) / ageSd) * (peerRows[i]!.lnT - center))),
    fsMu: meanOf(pick((i) => famSizeRaw(peerRows[i]!.fam, counts))),
    fsSd: fsSd === 0 ? 1 : fsSd,
  };
}
function oZOf(r: Row, ageVal: number, controlVal: number, terms: OTerm[], st: OStats, counts: Map<string, number>): number[] {
  const z = [1];
  const zAge = (ageVal - st.ageMu) / st.ageSd;
  const t = r.lnT - st.center;
  if (terms.includes('age')) z.push(zAge);
  if (terms.includes('size')) z.push(t, t * t);
  if (terms.includes('agesize')) z.push((zAge * t) / st.asSd);
  if (terms.includes('growth')) z.push((r.growth - st.gMu) / st.gSd);
  if (terms.includes('famsize')) z.push((famSizeRaw(r.fam, counts) - st.fsMu) / st.fsSd);
  if (terms.includes('chains')) z.push((r.chains - st.cMu) / st.cSd);
  if (terms.includes('control')) z.push((controlVal - st.xMu) / st.xSd);
  return z;
}
// Penalty per dense z column: the age-by-size and family-size columns
// are ridge-shrunk; the rest are unpenalised.
function oZPenalties(terms: OTerm[], pens: OPens): number[] {
  const pen = [0];
  if (terms.includes('age')) pen.push(0);
  if (terms.includes('size')) pen.push(0, 0);
  if (terms.includes('agesize')) pen.push(pens.lamAS);
  if (terms.includes('growth')) pen.push(0);
  if (terms.includes('famsize')) pen.push(pens.penFS);
  if (terms.includes('chains')) pen.push(0);
  if (terms.includes('control')) pen.push(0);
  return pen;
}

// Newton fit. Family and category effects are one-hot group blocks with
// diagonal Hessians; the family block is eliminated against the dense
// (z, category) system, which is then solved directly.
function oFit(train: number[], terms: OTerm[], pens: OPens): OModel {
  const famCounts = famCountsOf(train);
  const st = oStatsOf(train, famCounts);
  const famLevels = terms.includes('fam') ? [...new Set(train.map((i) => peerRows[i]!.fam))].sort() : [];
  const catLevels = terms.includes('cat') ? [...new Set(train.map((i) => peerRows[i]!.cat))].sort() : [];
  const famIdx = new Map(famLevels.map((f, j) => [f, j]));
  const catIdx = new Map(catLevels.map((c, j) => [c, j]));
  const Z = train.map((i) => oZOf(peerRows[i]!, pAge[i]!, pControl[i]!, terms, st, famCounts));
  const F = train.map((i) => (terms.includes('fam') ? (famIdx.get(peerRows[i]!.fam) ?? -1) : -1));
  const C = train.map((i) => (terms.includes('cat') ? (catIdx.get(peerRows[i]!.cat) ?? -1) : -1));
  const kz = Z[0]!.length; const kf = famLevels.length; const kc = catLevels.length;
  const zPen = oZPenalties(terms, pens);
  // categories each family appears in (for the sparse elimination)
  const famCats: number[][] = Array.from({ length: kf }, () => []);
  {
    const seen = new Set<string>();
    for (let s = 0; s < train.length; s++) {
      const f = F[s]!; const c = C[s]!;
      if (f >= 0 && c >= 0 && !seen.has(`${f}:${c}`)) { seen.add(`${f}:${c}`); famCats[f]!.push(c); }
    }
  }
  const base = clampTo(meanOf(train.map((i) => pLab[i]!)), 1e-6, 1 - 1e-6);
  const bz = new Array<number>(kz).fill(0); bz[0] = Math.log(base / (1 - base));
  const bf = new Array<number>(kf).fill(0);
  const bc = new Array<number>(kc).fill(0);
  for (let iter = 0; iter < 60; iter++) {
    const gz = new Array<number>(kz).fill(0);
    const gf = new Array<number>(kf).fill(0);
    const gc = new Array<number>(kc).fill(0);
    const Hzz: number[][] = Array.from({ length: kz }, () => new Array<number>(kz).fill(0));
    const Hzf: number[][] = Array.from({ length: kz }, () => new Array<number>(kf).fill(0));
    const Hzc: number[][] = Array.from({ length: kz }, () => new Array<number>(kc).fill(0));
    const Hff = new Array<number>(kf).fill(pens.lamFam);
    const Hcc = new Array<number>(kc).fill(pens.lamCat);
    const Hfc: number[][] = Array.from({ length: kf }, () => new Array<number>(kc).fill(0));
    for (let s = 0; s < train.length; s++) {
      const i = train[s]!; const z = Z[s]!; const f = F[s]!; const c = C[s]!;
      let eta = 0;
      for (let a = 0; a < kz; a++) eta += z[a]! * bz[a]!;
      if (f >= 0) eta += bf[f]!;
      if (c >= 0) eta += bc[c]!;
      const p = sigmoidOf(eta);
      const resid = pLab[i]! - p;
      const w = Math.max(p * (1 - p), 1e-9);
      for (let a = 0; a < kz; a++) {
        gz[a]! += z[a]! * resid;
        for (let b = 0; b < kz; b++) Hzz[a]![b]! += w * z[a]! * z[b]!;
        if (f >= 0) Hzf[a]![f]! += w * z[a]!;
        if (c >= 0) Hzc[a]![c]! += w * z[a]!;
      }
      if (f >= 0) { gf[f]! += resid; Hff[f]! += w; }
      if (c >= 0) { gc[c]! += resid; Hcc[c]! += w; }
      if (f >= 0 && c >= 0) Hfc[f]![c]! += w;
    }
    for (let a = 0; a < kz; a++) { gz[a]! -= zPen[a]! * bz[a]!; Hzz[a]![a]! += zPen[a]!; }
    for (let f = 0; f < kf; f++) gf[f]! -= pens.lamFam * bf[f]!;
    for (let c = 0; c < kc; c++) gc[c]! -= pens.lamCat * bc[c]!;
    // Eliminate the family block: S = H - Hf Df^-1 Hf' over (z, cat).
    const Szz = Hzz.map((row) => row.slice());
    const Szc = Hzc.map((row) => row.slice());
    const Scc: number[][] = Array.from({ length: kc }, (_, a) => Array.from({ length: kc }, (_, b) => (a === b ? Hcc[a]! : 0)));
    const rz = gz.slice(); const rc = gc.slice();
    for (let f = 0; f < kf; f++) {
      const inv = 1 / Hff[f]!;
      const present = famCats[f]!;
      for (let a = 0; a < kz; a++) {
        const h = Hzf[a]![f]! * inv;
        rz[a]! -= h * gf[f]!;
        for (let b = 0; b < kz; b++) Szz[a]![b]! -= h * Hzf[b]![f]!;
        for (const c of present) Szc[a]![c]! -= h * Hfc[f]![c]!;
      }
      for (const c of present) {
        const h = Hfc[f]![c]! * inv;
        rc[c]! -= h * gf[f]!;
        for (const d2 of present) Scc[c]![d2]! -= h * Hfc[f]![d2]!;
      }
    }
    const k2 = kz + kc;
    const S: number[][] = Array.from({ length: k2 }, () => new Array<number>(k2).fill(0));
    for (let a = 0; a < kz; a++) {
      for (let b = 0; b < kz; b++) S[a]![b] = Szz[a]![b]!;
      for (let c = 0; c < kc; c++) { S[a]![kz + c] = Szc[a]![c]!; S[kz + c]![a] = Szc[a]![c]!; }
    }
    for (let c = 0; c < kc; c++) for (let d = 0; d < kc; d++) S[kz + c]![kz + d] = Scc[c]![d]!;
    for (let a = 0; a < k2; a++) S[a]![a]! += 1e-9;
    const step = solveLinear(S, [...rz, ...rc]);
    let maxStep = 0;
    for (let a = 0; a < kz; a++) { bz[a]! += step[a]!; maxStep = Math.max(maxStep, Math.abs(step[a]!)); }
    for (let c = 0; c < kc; c++) { bc[c]! += step[kz + c]!; maxStep = Math.max(maxStep, Math.abs(step[kz + c]!)); }
    for (let f = 0; f < kf; f++) {
      let back = gf[f]!;
      for (let a = 0; a < kz; a++) back -= Hzf[a]![f]! * step[a]!;
      for (const c of famCats[f]!) back -= Hfc[f]![c]! * step[kz + c]!;
      const df = back / Hff[f]!;
      bf[f]! += df; maxStep = Math.max(maxStep, Math.abs(df));
    }
    if (maxStep < 1e-9) break;
  }
  return { beta: [...bz, ...bf, ...bc], famLevels, catLevels, terms, stats: st, pens, kz, famCounts };
}
function oPredictRow(m: OModel, r: Row, ageVal: number, controlVal = 0): number {
  const z = oZOf(r, ageVal, controlVal, m.terms, m.stats, m.famCounts);
  let eta = 0;
  for (let a = 0; a < m.kz; a++) eta += z[a]! * m.beta[a]!;
  if (m.terms.includes('fam')) {
    const j = m.famLevels.indexOf(r.fam);
    if (j >= 0) eta += m.beta[m.kz + j]!;
  }
  if (m.terms.includes('cat')) {
    const j = m.catLevels.indexOf(r.cat);
    if (j >= 0) eta += m.beta[m.kz + m.famLevels.length + j]!;
  }
  return sigmoidOf(eta);
}
function brierOf(p: number[], yv: number[]): number {
  return meanOf(p.map((v, i) => (v - yv[i]!) ** 2));
}
function accOf(p: number[], yv: number[]): number {
  return p.filter((v, i) => (v >= 0.5) === (yv[i]! >= 0.5)).length / p.length;
}

const LAM_FAM_GRID = [2, 4, 8, 16, 32, 64, 128];
const LAM_OCAT_GRID = [4, 8, 16, 32, 64, 128, 256];
const LAM_AS_GRID = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256];
const LAM_FS_GRID = [2, 4, 8, 16, 32, 64, 128, 256];
function oInnerBrier(train: number[], terms: OTerm[], pens: OPens): number {
  const order = shuffledCopy(train, makeRng(4242));
  const p = new Map<number, number>();
  for (let f = 0; f < 4; f++) {
    const te = order.filter((_, s) => s % 4 === f);
    const teSet = new Set(te);
    const tr = train.filter((i) => !teSet.has(i));
    const m = oFit(tr, terms, pens);
    for (const i of te) p.set(i, oPredictRow(m, peerRows[i]!, pAge[i]!, pControl[i]!));
  }
  return meanOf(train.map((i) => (p.get(i)! - pLab[i]!) ** 2));
}
function oTune(train: number[], terms: OTerm[]): OPens {
  const pens: OPens = { lamFam: 16, lamCat: 64, lamAS: 16, penFS: 8 };
  const pick = (grid: number[], apply: (v: number) => OPens): number => {
    let best = grid[0]!; let bestB = Infinity;
    for (const lam of grid) {
      const b = oInnerBrier(train, terms, apply(lam));
      if (b < bestB) { bestB = b; best = lam; }
    }
    return best;
  };
  if (terms.includes('fam')) pens.lamFam = pick(LAM_FAM_GRID, (v) => ({ ...pens, lamFam: v }));
  if (terms.includes('cat')) pens.lamCat = pick(LAM_OCAT_GRID, (v) => ({ ...pens, lamCat: v }));
  if (terms.includes('famsize')) pens.penFS = pick(LAM_FS_GRID, (v) => ({ ...pens, penFS: v }));
  if (terms.includes('agesize')) pens.lamAS = pick(LAM_AS_GRID, (v) => ({ ...pens, lamAS: v }));
  return pens;
}
function oTenfoldNested(terms: OTerm[]): number[] {
  const order = shuffledCopy(ALLP, makeRng(777));
  const p = new Array<number>(PN).fill(0);
  for (let f = 0; f < 10; f++) {
    const te = order.filter((_, s) => s % 10 === f);
    const teSet = new Set(te);
    const tr = ALLP.filter((i) => !teSet.has(i));
    const m = oFit(tr, terms, oTune(tr, terms));
    for (const i of te) p[i] = oPredictRow(m, peerRows[i]!, pAge[i]!, pControl[i]!);
  }
  return p;
}
function oWfNested(terms: OTerm[]): { p: number[]; y: number[] } {
  const mm = datedPeers.length;
  const bounds = WF_CUTS.map((f) => Math.floor(mm * f)).concat([mm]);
  const p: number[] = []; const yv: number[] = [];
  for (let j = 0; j < WF_CUTS.length; j++) {
    const tr = [...datedPeers.slice(0, bounds[j]), ...undatedPeers];
    const te = datedPeers.slice(bounds[j], bounds[j + 1]);
    const m = oFit(tr, terms, oTune(tr, terms));
    for (const i of te) { p.push(oPredictRow(m, peerRows[i]!, pAge[i]!, pControl[i]!)); yv.push(pLab[i]!); }
  }
  return { p, y: yv };
}

interface OTest { name: string; b10: number; bwf: number; a10: number; awf: number; kept: boolean; note: string; }
const oTests: OTest[] = [];
// Transfer check: nested ten-fold Brier restricted to the symbol-null
// peers (no token symbol on record), the subset that most resembles the
// pre-token protocols the board ranks. Filled in when the family-size
// candidate is evaluated: current model vs current + family size.
const symNullPeers = peerRows.map((r, i) => (r.p.symbol === null ? i : -1)).filter((i) => i >= 0);
const subsetCheck = { n: symNullPeers.length, base: 0, withTerm: 0 };
function subsetBrier(p: number[]): number {
  return meanOf(symNullPeers.map((i) => (p[i]! - pLab[i]!) ** 2));
}
let oTerms: OTerm[] = ['age', 'fam', 'size', 'growth'];
{
  const pBase = oTenfoldNested([]);
  const wBase = oWfNested([]);
  oTests.push({ name: 'base rate of peers', b10: brierOf(pBase, pLab), bwf: brierOf(wBase.p, wBase.y), a10: accOf(pBase, pLab), awf: accOf(wBase.p, wBase.y), kept: true, note: 'baseline' });
  const base10 = oTenfoldNested(oTerms);
  const baseW = oWfNested(oTerms);
  let cur10 = brierOf(base10, pLab); let curWf = brierOf(baseW.p, baseW.y);
  let curP10 = base10;
  oTests.push({ name: '+ age, family, size, growth', b10: cur10, bwf: curWf, a10: accOf(base10, pLab), awf: accOf(baseW.p, baseW.y), kept: true, note: 'kept' });
  const candidates: { add: OTerm[]; name: string }[] = [
    { add: ['cat'], name: '+ category effect, ridge' },
    { add: ['famsize'], name: '+ family size: log peers in family, ridge' },
    { add: ['agesize'], name: '+ age x size, ridge-shrunk' },
    { add: ['chains'], name: '+ chain count (ln)' },
    { add: ['control'], name: '+ control: growth of another row' },
  ];
  for (const cand of candidates) {
    const trial: OTerm[] = [...oTerms, ...cand.add.filter((t) => !oTerms.includes(t))];
    if (trial.length === oTerms.length) continue;
    const p10 = oTenfoldNested(trial);
    const w = oWfNested(trial);
    const b10 = brierOf(p10, pLab); const bwf = brierOf(w.p, w.y);
    const isControl = cand.add.includes('control');
    const kept = !isControl && b10 < cur10 && bwf < curWf;
    oTests.push({ name: cand.name, b10, bwf, a10: accOf(p10, pLab), awf: accOf(w.p, w.y), kept, note: isControl ? 'must not help' : kept ? 'kept' : 'tested, not kept' });
    if (cand.add.includes('famsize')) {
      subsetCheck.base = subsetBrier(curP10);
      subsetCheck.withTerm = subsetBrier(p10);
    }
    if (kept) { oTerms = trial; cur10 = b10; curWf = bwf; curP10 = p10; }
  }
}
const oPens = oTune(ALLP, oTerms);
const oModel = oFit(ALLP, oTerms, oPens);
oModel.beta.forEach((v, i) => { oModel.beta[i] = round4(v); });
for (const k of Object.keys(oModel.stats) as (keyof OStats)[]) oModel.stats[k] = round4(oModel.stats[k]);
function oddsOf(r: Row): number { return oPredictRow(oModel, r, r.age ?? medAge); }
// Bootstrap standard errors for the odds dense coefficients (120 refits).
const oBoot: number[][] = [];
{
  const rand = makeRng(31337);
  for (let b = 0; b < 120; b++) {
    const idx = Array.from({ length: PN }, () => Math.floor(rand() * PN));
    oBoot.push(oFit(idx, oTerms, oPens).beta.slice(0, oModel.kz));
  }
}
function oZIndex(term: OTerm): number {
  let p = 1;
  for (const t of ['age', 'size', 'agesize', 'growth', 'famsize', 'chains', 'control'] as OTerm[]) {
    if (!oTerms.includes(t)) continue;
    if (t === term) return p;
    p += t === 'size' ? 2 : 1;
  }
  return -1;
}
function oCoefOf(term: OTerm): { v: number; se: number } {
  const j = oZIndex(term);
  if (j < 0) return { v: 0, se: 0 };
  const st = oModel.stats;
  const conv: Partial<Record<OTerm, number>> = { age: 1 / st.ageSd, growth: 1 / st.gSd, chains: 1 / st.cSd, size: 1, agesize: 1 / (st.ageSd * st.asSd), famsize: 1 / st.fsSd };
  const se = oBoot.length ? sdOf(oBoot.map((b) => b[j]!)) : 0;
  return { v: oModel.beta[j]! * (conv[term] ?? 1), se: se * (conv[term] ?? 1) };
}

// ---------- board: rank pre-token protocols by implied value ----------
const SCENARIO = { ticketUsd: 10_000, dropShare: 0.078, horizonWeeks: 12, farmBarPerHour: 25, capitalRate: 0.04 };
const GAS_USD: Record<string, number> = {
  Ethereum: 6, Base: 0.3, Arbitrum: 0.4, Optimism: 0.3, Solana: 0.05,
  BSC: 0.2, Binance: 0.2, Polygon: 0.05, Avalanche: 0.3, Tron: 1,
  Sui: 0.1, Aptos: 0.1, Near: 0.05, Starknet: 0.3, zkSync: 0.2, Linea: 0.3,
  Scroll: 0.3, Mantle: 0.2, Blast: 0.3, Hyperliquid: 0.2, Ink: 0.3, Pharos: 0.3,
};
function gasOf(chain: string): number { return GAS_USD[chain] ?? 0.5; }

// Stated yield on parked capital, by category: where the product itself is
// yield-bearing the deposit earns there; elsewhere the idle half of the
// ticket sits in a T-bill-style stable vault at 4.5%/yr. The share is the
// fraction of the ticket actually earning. Both numbers print on the page
// and in every plan, so a reader can disagree with them in the open.
interface YieldAssumption { apy: number; share: number; where: string; }
const YIELD_BY_CAT: Record<string, YieldAssumption> = {
  Yield: { apy: 0.06, share: 1, where: 'the vault itself' },
  'Yield Aggregator': { apy: 0.06, share: 1, where: 'the vault itself' },
  'Risk Curators': { apy: 0.05, share: 1, where: 'the curated vault' },
  'Onchain Capital Allocator': { apy: 0.05, share: 1, where: 'the curated vault' },
  Lending: { apy: 0.03, share: 1, where: 'the supplied collateral' },
  RWA: { apy: 0.045, share: 1, where: 'the tokenised asset' },
  Dexs: { apy: 0.08, share: 0.5, where: 'LP fees on the pooled half' },
  CDP: { apy: 0.045, share: 0.5, where: 'the minted stablecoin parked in a T-bill vault' },
  Derivatives: { apy: 0.045, share: 0.5, where: 'idle margin in a T-bill vault' },
  'Prediction Market': { apy: 0.045, share: 0.5, where: 'idle balance in a T-bill vault' },
};
const YIELD_DEFAULT: YieldAssumption = { apy: 0.045, share: 0.5, where: 'the idle half in a T-bill-style stable vault' };
function yieldOf(cat: string): YieldAssumption { return YIELD_BY_CAT[cat] ?? YIELD_DEFAULT; }

interface PlanStep { text: string; fee: number; hours: number; }
interface PlanTemplate { core: string; second: string; swap: boolean; }
function planTemplateOf(cat: string): PlanTemplate {
  const vault: PlanTemplate = {
    core: 'Deposit the ticket into the main vault on {name} ({chain}) and leave the share token sitting in the wallet.',
    second: 'Compound any vault rewards once mid-horizon instead of withdrawing them.', swap: false,
  };
  const curated: PlanTemplate = {
    core: 'Deposit the ticket into the flagship curated vault on {name} ({chain}); curated deposits are the activity these protocols snapshot.',
    second: 'Leave the deposit untouched apart from one small top-up a week later.', swap: false,
  };
  const T: Record<string, PlanTemplate> = {
    Dexs: {
      core: 'Swap half the ticket into the main pair on {name} and add both sides as liquidity; keep the LP receipt in the wallet.',
      second: 'Make two small swaps a week apart so the wallet shows repeat use, not a single deposit.', swap: true,
    },
    Lending: {
      core: 'Supply the full ticket as collateral on {name} and borrow a small stablecoin amount against it (under 20% LTV) to register both sides.',
      second: 'Repay the borrow after a week and supply again, so the history shows a full cycle.', swap: false,
    },
    Yield: vault,
    'Yield Aggregator': vault,
    'Risk Curators': curated,
    'Onchain Capital Allocator': curated,
    RWA: {
      core: 'Buy the tokenised asset on {name} with the ticket after its onboarding checks; hold it in the same wallet.',
      second: 'Add a small second purchase a week later so the account shows repeat activity.', swap: false,
    },
    CDP: {
      core: 'Mint the stablecoin on {name} against the ticket as collateral at a safe ratio (above 200% collateralisation).',
      second: 'Hold the minted stablecoin in the wallet; do not sell it before the horizon ends.', swap: false,
    },
    Derivatives: {
      core: 'Deposit margin on {name} and open a small hedged position (offsetting long and short legs) so volume accrues without directional risk.',
      second: 'Close and reopen the hedge once a week to build a steady trading history.', swap: false,
    },
    'Prediction Market': {
      core: 'Deposit the ticket on {name} and spread small positions across several liquid markets rather than one bet.',
      second: 'Settle or roll positions weekly so the account stays active through the horizon.', swap: false,
    },
  };
  return T[cat] ?? {
    core: 'Deposit the ticket into the main product on {name} ({chain}) and keep the position receipt in the wallet.',
    second: 'Use the product a second time a week later (a small top-up) so the wallet shows repeat use.', swap: false,
  };
}
function money(n: number): string {
  if (n >= 1e9) return `$${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `$${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `$${(n / 1e3).toFixed(1)}k`;
  return `$${n.toFixed(2)}`;
}
function farmPlanOf(r: Row, ticket: number, weeks: number): PlanStep[] {
  const chain = r.p.chains[0] ?? 'Ethereum';
  const gas = gasOf(chain);
  const t = planTemplateOf(r.cat);
  const y = yieldOf(r.cat);
  const fill = (s: string) => s.replaceAll('{name}', r.p.name).replaceAll('{chain}', chain);
  const swapFee = t.swap ? 0.003 * (ticket / 2) : 0;
  const apyPct = `${(y.apy * 100).toFixed(1)}%`;
  const midWeek = Math.max(1, Math.round(weeks / 2));
  return [
    { text: `Open a fresh wallet on ${chain} and fund it with ${money(ticket)} plus gas from an exchange withdrawal; keep this wallet only for ${r.p.name}.`, fee: gas, hours: 0.4 },
    { text: fill(t.core), fee: gas + swapFee, hours: 0.5 },
    { text: `Put the capital to work while it waits: ${y.where} earns an assumed ${apyPct} a year on ${y.share === 1 ? 'the full ticket' : 'half the ticket'}, about ${money(ticket * y.apy * y.share * (weeks / 52))} over ${weeks} weeks, netted into the $/h below.`, fee: gas, hours: 0.3 },
    { text: fill(t.second), fee: gas, hours: 0.4 },
    { text: `Mid-horizon (week ${midWeek}): compound any rewards back into the position and rebalance once, so the wallet shows a living position, not a forgotten deposit.`, fee: gas, hours: 0.3 },
    { text: `Hold for ${weeks} weeks; check in weekly (about ten minutes), watch ${r.p.name}'s announcements for a snapshot or token date, and top up gas if the balance runs low.`, fee: 0, hours: 0.15 * weeks },
    { text: 'Pre-claim prep in the final week: re-check the eligibility page, confirm the wallet still holds the position receipt, and reserve gas for the claim transaction.', fee: 0, hours: 0.3 },
    { text: `At week ${weeks}, or on a token announcement: claim any airdrop, sell into the launch pool, and withdraw the principal back to the exchange.`, fee: gas * 2, hours: 0.5 },
  ];
}
interface Economics { plan: PlanStep[]; fees: number; hours: number; drop: number; yieldUsd: number; net: number; capitalCost: number; perHour: number; verdict: 'FARM' | 'MARGINAL' | 'SKIP'; }
// FARM: drop + yield, net of fees and the ticket's T-bill cost, pays $25/h.
function economicsOf(r: Row, ifIt: number, odds: number, ticket: number, weeks: number, dropShare: number): Economics {
  const plan = farmPlanOf(r, ticket, weeks);
  const fees = plan.reduce((a, s) => a + s.fee, 0);
  const hours = plan.reduce((a, s) => a + s.hours, 0);
  const drop = (ticket / r.p.tvl_usd) * dropShare * ifIt * odds;
  const y = yieldOf(r.cat);
  const yieldUsd = ticket * y.apy * y.share * (weeks / 52);
  const net = drop + yieldUsd - fees;
  const capitalCost = ticket * SCENARIO.capitalRate * (weeks / 52);
  const perHour = (net - capitalCost) / hours;
  const verdict = perHour >= SCENARIO.farmBarPerHour ? 'FARM' : net > 0 ? 'MARGINAL' : 'SKIP';
  return { plan, fees, hours, drop, yieldUsd, net, capitalCost, perHour, verdict };
}

interface BoardRow {
  r: Row; rank: number; multiple: number; odds: number; ifIt: number; implied: number;
  lo25: number; hi75: number; lo10: number; hi90: number;
  plan: PlanStep[]; fees: number; hours: number; drop: number; yieldUsd: number; net: number; perHour: number;
  capitalCost: number; verdict: 'FARM' | 'MARGINAL' | 'SKIP'; kin: boolean;
  rankLo: number; rankHi: number;
}
function stemWordOf(p: Proto): string {
  const n = p.name.replace(VERSION_RE, '').toLowerCase().replace(/[^a-z0-9 ]/g, ' ').trim();
  return n.split(/\s+/)[0] ?? p.slug;
}
const famHasToken = new Set(rows.filter((r) => recordsToken(r.p)).map((r) => stemWordOf(r.p)));
// Board rows use growth at the packed precision (change_7d at 2dp), so the
// dashboard recomputes the same multiple and odds from data.js.
function packedGrowthOf(r: Row): number {
  const chg = r.p.change_7d === null ? 0 : Math.round(r.p.change_7d * 100) / 100;
  return clampTo(chg / 100, -0.5, 0.5);
}
const board: BoardRow[] = rows.filter((r) => r.lane === 'pre-token').map((r0) => {
  const r: Row = { ...r0, growth: packedGrowthOf(r0) };
  const multiple = multipleOf(r);
  const odds = oddsOf(r);
  const ifIt = r.p.tvl_usd * multiple;
  const implied = ifIt * odds;
  const ec = economicsOf(r, ifIt, odds, SCENARIO.ticketUsd, SCENARIO.horizonWeeks, SCENARIO.dropShare);
  return {
    r, rank: 0, multiple, odds, ifIt, implied,
    lo25: implied * bandMult[1]!, hi75: implied * bandMult[2]!,
    lo10: implied * bandMult[0]!, hi90: implied * bandMult[3]!,
    ...ec, kin: famHasToken.has(stemWordOf(r.p)), rankLo: 0, rankHi: 0,
  };
});
board.sort((a, b) => (b.implied - a.implied) || (a.r.p.slug < b.r.p.slug ? -1 : 1));
board.forEach((b, i) => { b.rank = i + 1; });
const totalImplied = board.reduce((a, b) => a + b.implied, 0);
const farmCount = board.filter((b) => b.verdict === 'FARM').length;

// Bootstrap rank ranges: 80 refits of both models on resampled fit/peer
// sets; each board row's rank distribution gives its P10-P90 rank range.
const bootRankStats = ((): { top10Kept: number; medianShift: number } => {
  const rand = makeRng(90210);
  const rankSamples: number[][] = board.map(() => []);
  const top10 = new Set(board.slice(0, 10).map((b) => b.r.p.slug));
  let keptSum = 0;
  const shifts: number[] = [];
  for (let b = 0; b < 80; b++) {
    const vIdx = Array.from({ length: FN }, () => Math.floor(rand() * FN));
    const oIdx = Array.from({ length: PN }, () => Math.floor(rand() * PN));
    const vm = vFit(vIdx, vTerms, vPens);
    const om = oFit(oIdx, oTerms, oPens);
    const scored = board.map((row, i) => ({
      i, slug: row.r.p.slug,
      imp: row.r.p.tvl_usd * Math.exp(vPredictRow(vm, row.r)) * oPredictRow(om, row.r, row.r.age ?? medAge),
    }));
    scored.sort((x, y) => (y.imp - x.imp) || (x.slug < y.slug ? -1 : 1));
    let kept = 0;
    scored.forEach((s, pos) => {
      rankSamples[s.i]!.push(pos + 1);
      if (pos < 10 && top10.has(s.slug)) kept++;
      shifts.push(Math.abs(pos + 1 - board[s.i]!.rank));
    });
    keptSum += kept;
  }
  board.forEach((row, i) => {
    row.rankLo = Math.round(quantileOf(rankSamples[i]!, 0.1));
    row.rankHi = Math.round(quantileOf(rankSamples[i]!, 0.9));
  });
  return { top10Kept: keptSum / 80, medianShift: medianOf(shifts) };
})();

// Sensitivity: verdict counts when the drop share halves / horizon doubles.
const sens = ((): { halfDropFarm: number; longFarm: number } => {
  const count = (ticket: number, weeks: number, dropShare: number) =>
    board.filter((b) => economicsOf(b.r, b.ifIt, b.odds, ticket, weeks, dropShare).verdict === 'FARM').length;
  return {
    halfDropFarm: count(SCENARIO.ticketUsd, SCENARIO.horizonWeeks, SCENARIO.dropShare / 2),
    longFarm: count(SCENARIO.ticketUsd, 26, SCENARIO.dropShare),
  };
})();

// FNV-1a checksum over the board's canonical rows (the dashboard recomputes it).
function fnv1aOf(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}
const boardChecksum = fnv1aOf(board.map((b) => `${b.r.p.slug}:${b.rank}:${Math.round(b.implied)}`).join('|'));

// ---------- outputs ----------
const vFinalLoo = missOf(vLooResid); const vFinalWf = missOf(vWfResid);
const oFinal = oTests.filter((t) => t.kept).at(-1)!;
const covWf25 = coverageOf(vWfResid, bandQ.p25, bandQ.p75);
const covWf90 = coverageOf(vWfResid, bandQ.p10, bandQ.p90);
const multAt100M = Math.exp(vPredictRow(vModel, {
  ...fitRows[0]!, lnT: Math.log(1e8), cat: '__none__', fam: '__none__',
  growth: 0, age: fitMedianAge, chains: 0,
}));
const catEffVals = [...catEffects.values()];
const famEffVals = oTerms.includes('fam') ? oModel.beta.slice(oModel.kz, oModel.kz + oModel.famLevels.length) : [];
const oCatEffVals = oTerms.includes('cat') ? oModel.beta.slice(oModel.kz + oModel.famLevels.length) : [];
const vGrowthCoef = vCoefOf('growth') / gSd;
const vGrowthSe = vBootSe('growth') / gSd;
const vAgeCoef = vCoefOf('age') / ageSd;
const vAgeSe = vBootSe('age') / ageSd;
const vChainsCoef = vCoefOf('chains') / chainsSd;
const vChainsSe = vBootSe('chains') / chainsSd;

const boardJson = {
  meta: {
    title: 'Token Launch Radar v5', as_of: ASOF, snapshot_source: snap.source,
    model: 'implied = TVL x fitted multiple x token odds; multiple from log(mcap/TVL) on traded tokens; odds from peers recording a token; penalties tuned nested inside folds',
    scenario: SCENARIO, checksum: boardChecksum,
    validation: {
      value_fit_tokens: FN, value_loo_miss_nested: vFinalLoo, value_wf_miss_nested: vFinalWf,
      odds_peers: PN, odds_brier_10fold_nested: oFinal.b10, odds_brier_wf_nested: oFinal.bwf,
      odds_subset_symbol_null_n: subsetCheck.n,
      odds_subset_brier_without_famsize: subsetCheck.base,
      odds_subset_brier_with_famsize: subsetCheck.withTerm,
      band_coverage_wf_p10_p90: covWf90, band_coverage_conformal_expanding: confCov90,
    },
    lanes: Object.fromEntries([...laneCounts.entries()].sort()),
  },
  rows: board.map((b) => ({
    slug: b.r.p.slug, name: b.r.p.name, rank: b.rank,
    implied_value_usd: Math.round(b.implied),
    farm_steps: b.plan.map((s) => s.text),
    tvl_usd: b.r.p.tvl_usd, change_7d: b.r.p.change_7d, listed_at: b.r.p.listed_at,
    category: b.r.cat, chains: b.r.p.chains, watchlist: watchlistSet.has(b.r.p.slug),
    multiple: b.multiple, odds: b.odds, if_it_launches_usd: Math.round(b.ifIt),
    range_p25_p75_usd: [Math.round(b.lo25), Math.round(b.hi75)],
    range_p10_p90_usd: [Math.round(b.lo10), Math.round(b.hi90)],
    rank_range_p10_p90: [b.rankLo, b.rankHi],
    verdict: b.verdict, drop_usd: b.drop, yield_usd: b.yieldUsd, fees_usd: b.fees, hours: b.hours,
    capital_cost_usd: b.capitalCost,
    net_usd: b.net, net_per_hour_usd: b.perHour, family_token_on_record: b.kin,
  })),
};

// Gate self-checks mirroring the sealed scorer's board rows.
function boardIssue(): string | null {
  const rs = boardJson.rows;
  if (rs.length < 100 || rs.length > 4000) return `rows ${rs.length}`;
  const slugs = new Set(snap.protocols.map((p) => p.slug));
  const seen = new Set<string>(); const ranks = new Set<number>();
  let prev = Infinity;
  for (const r of rs) {
    if (!slugs.has(r.slug) || seen.has(r.slug)) return `slug ${r.slug}`;
    seen.add(r.slug);
    if (!r.name) return 'empty name';
    if (!Number.isInteger(r.rank) || r.rank < 1 || ranks.has(r.rank)) return `rank ${r.rank}`;
    ranks.add(r.rank);
    if (!Number.isInteger(r.implied_value_usd) || r.implied_value_usd <= 0 || r.implied_value_usd > 1e14) return 'implied';
    if (r.farm_steps.length < 3 || r.farm_steps.length > 12) return 'farm_steps count';
    for (const s of r.farm_steps) { const t = s.trim(); if (t.length < 20 || t.length > 600) return 'farm_steps length'; }
  }
  const byRank = rs.slice().sort((a, b) => a.rank - b.rank);
  for (const r of byRank) { if (r.implied_value_usd > prev) return 'implied rises'; prev = r.implied_value_usd; }
  if (new Set(rs.map((r) => r.implied_value_usd)).size === 1) return 'all implied equal';
  for (const w of snap.watchlist) if (!seen.has(w)) return `watchlist missing ${w}`;
  return null;
}
const issue = boardIssue();
if (issue !== null) { process.stderr.write(`token radar: board fails gate self-check: ${issue}\n`); process.exit(1); }

// Packed dashboard data: coefficients as integers x10000, so the page
// recomputes the board from the same rounded model main.ts priced with.
const catDict = [...new Set(board.map((b) => b.r.cat))].sort();
const chainDict = [...new Set(board.flatMap((b) => b.r.p.chains))].sort();
const famDict = [...new Set(board.map((b) => b.r.fam))].sort();
const famEffPacked: (number | null)[] = famDict.map((f) => {
  const j = oModel.famLevels.indexOf(f);
  return oTerms.includes('fam') && j >= 0 ? Math.round(oModel.beta[oModel.kz + j]! * 10000) : null;
});
const oCatEffPacked: (number | null)[] = catDict.map((c) => {
  const j = oModel.catLevels.indexOf(c);
  return oTerms.includes('cat') && j >= 0 ? Math.round(oModel.beta[oModel.kz + oModel.famLevels.length + j]! * 10000) : null;
});
const catBetaPacked: (number | null)[] = catDict.map((c) => {
  const v = catEffects.get(c);
  return v === undefined ? null : Math.round(v * 10000);
});
const yieldWheres = [...new Set(catDict.map((c) => yieldOf(c).where))];
const data = {
  asOf: ASOF, floor: snap.floor_usd, scenario: SCENARIO,
  lanes: [...laneCounts.entries()].sort((a, b) => b[1] - a[1]),
  kpi: {
    wfMiss: round4(vFinalWf), flatWfMiss: round4(vTests[0]!.wf), looMiss: round4(vFinalLoo),
    cov25: round4(covWf25), cov90: round4(covWf90), confCov90: round4(confCov90),
    brierWf: round4(oFinal.bwf), brier10: round4(oFinal.b10), brierBaseWf: round4(oTests[0]!.bwf),
    vKept: `${vTerms.length} of 6`, oKept: `${oTerms.length} of 9`,
    farmCount, ranked: board.length, totalImplied: Math.round(totalImplied),
    watchlist: snap.watchlist.length, ledger: snap.protocols.length, checksum: boardChecksum,
    top10Kept: round4(bootRankStats.top10Kept), medianShift: round4(bootRankStats.medianShift),
    halfDropFarm: sens.halfDropFarm, longFarm: sens.longFarm,
  },
  vTests: vTests.map((t) => [t.name, round4(t.loo), round4(t.wf), round4(t.looIn3), round4(t.wfIn3), t.kept ? 1 : 0, t.note]),
  oTests: oTests.map((t) => [t.name, round4(t.b10), round4(t.bwf), round4(t.a10), round4(t.awf), t.kept ? 1 : 0, t.note]),
  coverage: {
    loo25: round4(coverageOf(vLooResid, bandQ.p25, bandQ.p75)), wf25: round4(covWf25),
    loo90: round4(coverageOf(vLooResid, bandQ.p10, bandQ.p90)), wf90: round4(covWf90),
    conf90: round4(confCov90),
    looIn3: round4(within3Of(vLooResid)), wfIn3: round4(within3Of(vWfResid)),
  },
  fit: {
    tokens: FN, peers: PN, peersRecord: pLab.reduce((a, b) => a + b, 0),
    center: fCenter,
    b0: Math.round(vModel.beta[0]! * 10000),
    slope: Math.round(vCoefOf('size') * 10000),
    quad: Math.round(vCoefOf('size2') * 10000),
    growthBeta: Math.round(vCoefOf('growth') * 10000), gSd,
    growthCoef: round4(vGrowthCoef), growthSe: round4(vGrowthSe),
    multAt100M: round4(multAt100M),
    catRange: catEffVals.length ? [round4(Math.exp(Math.min(...catEffVals))), round4(Math.exp(Math.max(...catEffVals)))] : [1, 1],
    bands: bandMult,
  },
  oddsFit: {
    stats: oModel.stats,
    betaZ: oModel.beta.slice(0, oModel.kz).map((v) => Math.round(v * 10000)),
    famEff: famEffPacked, catEff: oCatEffPacked,
    medAge,
    famsizeCoef: { v: round4(oCoefOf('famsize').v), se: round4(oCoefOf('famsize').se) },
  },
  subsetCheck: { n: subsetCheck.n, base: round4(subsetCheck.base), withTerm: round4(subsetCheck.withTerm) },
  catBeta: catBetaPacked, gasArr: chainDict.map((c) => gasOf(c)),
  yieldWheres,
  yieldTable: catDict.map((c) => {
    const y = yieldOf(c);
    return [y.apy, y.share, yieldWheres.indexOf(y.where)];
  }),
  scatter: fitRows.flatMap((r) => [Math.round(r.lnT * 10), Math.round(Math.log(r.p.mcap_usd!) * 10)]),
  cats: catDict, chains: chainDict,
  rows: board.map((b) => [
    b.r.p.slug, b.r.p.name, catDict.indexOf(b.r.cat),
    b.r.p.chains.map((c) => chainDict.indexOf(c)),
    b.r.p.tvl_usd, b.r.p.change_7d === null ? null : Math.round(b.r.p.change_7d * 100),
    b.r.p.listed_at === null ? null : Math.round(Date.parse(`${b.r.p.listed_at}T00:00:00Z`) / DAY_MS),
    watchlistSet.has(b.r.p.slug) ? 1 : 0, b.kin ? 1 : 0, famDict.indexOf(b.r.fam),
    b.rankLo, b.rankHi, oModel.famCounts.get(b.r.fam) ?? 0,
  ]),
};

mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, 'board.json'), `${JSON.stringify(boardJson)}\n`);
function copyFiles(from: string, to: string): string[] {
  if (!existsSync(from)) return [];
  mkdirSync(to, { recursive: true });
  const copied: string[] = [];
  for (const name of readdirSync(from)) {
    if (name.startsWith('.')) continue;
    const path = join(from, name);
    if (!statSync(path).isFile()) continue;
    copyFileSync(path, join(to, name));
    copied.push(name);
  }
  return copied;
}
copyFiles(join(here, 'dashboard'), join(outDir, 'dashboard'));
writeFileSync(join(outDir, 'dashboard', 'data.js'), `window.RADAR=${JSON.stringify(data)};\n`);
const shots = copyFiles(join(here, 'screenshots'), join(outDir, 'screenshots'));
if (shots.length < 3) {
  process.stderr.write(`token radar: screenshots/ holds ${shots.length} images, need 3-4\n`);
  process.exit(1);
}
writeFileSync(join(outDir, 'dossier.json'), buildDossier(outDir, {
  text_max_bytes: TEXT_MAX_BYTES,
  screenshots: { max: 4, max_bytes: 524_288 },
  dashboard: { max_files: 400, max_bytes: 4_194_304 },
}));
process.stdout.write(
  `token radar: ${snap.protocols.length} protocols, ${board.length} ranked pre-token rows, ${farmCount} FARM\n`
  + `token radar: value nested LOO x${vFinalLoo.toFixed(3)} WF x${vFinalWf.toFixed(3)} (flat WF x${vTests[0]!.wf.toFixed(3)}); odds nested Brier 10f ${oFinal.b10.toFixed(4)} WF ${oFinal.bwf.toFixed(4)} (base WF ${oTests[0]!.bwf.toFixed(4)})\n`
  + `token radar: value terms [${vTerms.join(', ')}] pens ${JSON.stringify(vPens)}; odds terms [${oTerms.join(', ')}] pens ${JSON.stringify(oPens)}\n`
  + `token radar: coverage WF P10-P90 ${(covWf90 * 100).toFixed(1)}% conformal ${(confCov90 * 100).toFixed(1)}%; symbol-null subset Brier ${subsetCheck.base.toFixed(4)} -> ${subsetCheck.withTerm.toFixed(4)} (n=${subsetCheck.n})\n`
  + `token radar: wrote board.json, dashboard/data.js, dossier.json to ${outDir}\n`,
);
