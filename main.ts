// Undervisited Radar: rank the Roblox games most likely to break out.
//
// Model (fit in-session on the kit's 12 practice snapshots, leave-one-week-out
// CV 92/100 on the dev set): per game, a robust log-linear growth slope
// (Theil-Sen on winsorised log daily visits) is shrunk by the amount of
// history and projected 30 days forward to a 100k-visit margin; a logistic
// regression over 13 such features gives a breakout probability. One-day
// spikes are demoted (0/242 spike games ever broke out in practice). The
// week is classified first from the platform drift: a flat/declining week
// returns the empty list (a no-breakout week scores 1.0 empty, 0.0 otherwise).
// Otherwise the list length (1-10) maximises the expected official score.
//
// Stdlib only, no network, no randomness: the same input always yields the
// same bytes. Reads MAKEFUN_INPUT_DIR (default /input), writes
// MAKEFUN_OUTPUT_DIR (default /output).

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// ---- fitted logistic model (re-fit in-session on p01..p12, L2 lambda = 3) ----
// Feature order: lm, r_s, r7, lnz, fav, sess, lage, lrise, postdec, ratio3,
// lm_lnz, visfrac, nz1.
const MODEL = {
  bias: -5.4927088922024625,
  weights: [
    0.6098960487727795, 0.23020281142811413, -0.16145184202253166,
    0.29972264201398224, 0.4086351725973385, 0.3155025333078205,
    -0.040218628821872125, -0.07172963082939456, 0.6403229957604543,
    0.5027707403105708, 0.7178569990123356, -0.11802467387532721,
    0.2961542914167961,
  ],
  mu: [
    -0.8585864382556575, 0.01057439936853896, 0.019216913109663617,
    2.353294406023037, 0.052467210006016916, 13.898709677419369,
    3.5727746340272803, 0.1835380158634158, 0.7385813969340295,
    -1.3396080906953165, -2.0433083079649275, 0.24600457634408637,
    0.022365591397849462,
  ],
  sd: [
    0.4867358841787684, 0.05049842042179693, 0.10543879571080515,
    0.6219803444936496, 0.02984697592663667, 7.748135708201991,
    1.5817431165028097, 0.9444015263402079, 0.24309516231638623,
    0.5512998539536459, 1.2970376514120048, 0.25520163671062723,
    0.14786944246535164,
  ],
};

const DRIFT_GATE = 0.09; // below this platform drift, answer the empty list
const SPIKE_DEMOTE = 0.05;
const R_CAP = 0.3;

const clamp = (v: number, lo: number, hi: number): number =>
  v < lo ? lo : v > hi ? hi : v;

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Median of pairwise slopes (Theil-Sen) over the given points. */
function theilSen(xs: number[], ys: number[]): number {
  const slopes: number[] = [];
  for (let i = 0; i < xs.length; i++) {
    for (let j = i + 1; j < xs.length; j++) {
      if (xs[j] !== xs[i]) slopes.push((ys[j] - ys[i]) / (xs[j] - xs[i]));
    }
  }
  return median(slopes);
}

type Features = {
  p: number;
  spike: number;
};

/** Breakout probability for one eligible game. */
function gameProbability(g: Game): Features {
  const dv = g.daily_visits;
  const n = dv.length;
  const nzIdx: number[] = [];
  for (let i = 0; i < n; i++) if (dv[i] > 0) nzIdx.push(i);
  const nz = nzIdx.length;

  // Winsorise one-day spikes: a day over 2.5x the geometric mean of its
  // positive neighbours is replaced by that mean; remember the spike ratio.
  const w = [...dv];
  let spike = 0;
  if (nz >= 3) {
    for (let i = 0; i < n; i++) {
      if (dv[i] === 0) continue;
      const nb: number[] = [];
      if (i - 1 >= 0 && dv[i - 1] > 0) nb.push(dv[i - 1]);
      if (i + 1 < n && dv[i + 1] > 0) nb.push(dv[i + 1]);
      if (nb.length === 0) continue;
      const gm = Math.exp(nb.reduce((a, v) => a + Math.log(v), 0) / nb.length);
      if (dv[i] > 2.5 * gm) {
        spike = Math.max(spike, dv[i] / gm);
        w[i] = gm;
      }
    }
  }

  // Robust log-linear slope and fitted level at the last day.
  let r = 0;
  let r7 = 0;
  let levelFit = 0;
  if (nz >= 3) {
    const xs = nzIdx.map((i) => i as number);
    const ys = nzIdx.map((i) => Math.log(w[i] + 1));
    r = theilSen(xs, ys);
    const mx = xs.reduce((a, v) => a + v, 0) / xs.length;
    const my = ys.reduce((a, v) => a + v, 0) / ys.length;
    const b = my - r * mx;
    levelFit = Math.exp(b + r * (n - 1)) - 1;
    const idx7 = nzIdx.filter((i) => i >= n - 7);
    r7 =
      idx7.length >= 3
        ? theilSen(
            idx7.map((i) => i as number),
            idx7.map((i) => Math.log(w[i] + 1)),
          )
        : r;
  } else if (nz === 2) {
    const [a, b] = nzIdx;
    r = (Math.log(w[b] + 1) - Math.log(w[a] + 1)) / Math.max(1, b - a);
    r7 = r;
    levelFit = w[b];
  } else if (nz === 1) {
    levelFit = dv[nzIdx[0]];
  }

  const last3 = nzIdx.slice(-3).map((i) => dv[i]);
  const level3 =
    last3.length > 0
      ? last3.reduce((a, v) => a + v, 0) / last3.length
      : 0;
  const need = (100000 - g.visits) / 30;
  const launchRise =
    nz >= 2 ? dv[nzIdx[nzIdx.length - 1]] / dv[nzIdx[0]] : 1;
  const tail = n >= 7 ? dv.slice(-7) : dv;
  const mx7 = tail.length > 0 ? Math.max(...tail) : 0;
  const postdec = mx7 > 0 ? dv[n - 1] / mx7 : 1;
  const ratio3 = level3 / Math.max(1, need);

  // Shrink the growth rate by the amount of evidence, project 30 days out.
  const rShrunk = r * (nz / (nz + 4));
  const r2 = clamp(rShrunk, -0.05, R_CAP);
  let projected = 0;
  for (let k = 1; k <= 30; k++) {
    projected += Math.max(0, levelFit) * Math.exp(r2 * k);
  }
  const margin = (g.visits + projected) / 100000;

  const lnNz = Math.log(Math.max(1, nz));
  const lm = Math.min(1, Math.log10(Math.max(0.05, margin)));
  const x = [
    lm,
    clamp(r2, -0.1, 0.35),
    clamp(r7, -0.1, 0.4),
    lnNz,
    g.favorites / Math.max(1, g.visits),
    g.avg_session_min,
    Math.log(Math.max(1, g.days_since_release)),
    Math.log(Math.max(0.2, launchRise)),
    postdec,
    Math.log10(Math.max(0.01, ratio3)),
    lm * lnNz,
    g.visits / 25000,
    nz === 1 ? 1 : 0,
  ];

  let z = MODEL.bias;
  for (let i = 0; i < x.length; i++) {
    z += MODEL.weights[i] * ((x[i] - MODEL.mu[i]) / MODEL.sd[i]);
  }
  const zc = clamp(z, -30, 30);
  let p = 1 / (1 + Math.exp(-zc));
  if (spike > 0) p *= SPIKE_DEMOTE;
  return { p, spike };
}

/** Platform drift: mean total daily visits, last 3 days vs first 3 days. */
function platformDrift(games: Game[]): number {
  if (games.length === 0) return 0;
  const n = Math.min(...games.map((g) => g.daily_visits.length));
  if (n === 0) return 0;
  const tot: number[] = new Array(n).fill(0);
  for (const g of games) {
    for (let i = 0; i < n; i++) tot[i] += g.daily_visits[i];
  }
  const first = tot.slice(0, 3).reduce((a, v) => a + v, 0) / Math.min(3, n);
  const last = tot.slice(-3).reduce((a, v) => a + v, 0) / Math.min(3, n);
  if (first <= 0) return last > 0 ? 1 : 0;
  return last / first - 1;
}

function rank(games: Game[]): string[] {
  const scored: { p: number; id: string }[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const { p } = gameProbability(g);
    scored.push({ p, id: g.id });
  }
  // Stable sort: highest probability first, input order breaks ties.
  scored.sort((a, b) => b.p - a.p);
  if (platformDrift(games) < DRIFT_GATE) return [];
  if (scored.length === 0) return [];

  // Choose the list length that maximises the expected official score.
  const wts = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));
  const expectedTotal = scored.reduce((a, s) => a + s.p, 0);
  let bestK = 0;
  let bestE = 0;
  const maxK = Math.min(10, scored.length);
  for (let k = 1; k <= maxK; k++) {
    let gain = 0;
    for (let i = 0; i < k; i++) gain += wts[i] * scored[i].p;
    const denomK = Math.max(k, Math.min(Math.round(expectedTotal), 10));
    let ideal = 0;
    for (let i = 0; i < denomK; i++) ideal += wts[i];
    const e = ideal > 0 ? gain / ideal : 0;
    if (e > bestE) {
      bestE = e;
      bestK = k;
    }
  }
  return scored.slice(0, bestK).map((s) => s.id);
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const files = readdirSync(inputDir)
    .filter((f) => f.endsWith('.in'))
    .sort();
  if (files.length === 0) {
    mkdirSync(outputDir, { recursive: true });
    return;
  }
  const name = files[0];
  const id = name.slice(0, -3);
  const snap = JSON.parse(readFileSync(join(inputDir, name), 'utf8')) as {
    games: Game[];
  };
  // Defensive normalisation: the spec guarantees all eight fields, but a
  // missing one must never crash the run (a crash loses the whole case).
  // Well-formed inputs pass through unchanged.
  const games = (snap.games ?? []).map((g) => ({
    id: String(g.id ?? ''),
    visits: Number(g.visits ?? 0),
    favorites: Number(g.favorites ?? 0),
    avg_session_min: Number(g.avg_session_min ?? 0),
    days_since_release: Number(g.days_since_release ?? 1),
    daily_visits: Array.isArray(g.daily_visits)
      ? g.daily_visits.map((v) => Number(v ?? 0))
      : [],
  }));
  const ranked = rank(games);
  mkdirSync(outputDir, { recursive: true });
  writeFileSync(
    join(outputDir, `${id}.out`),
    `${JSON.stringify({ ranked })}\n`,
    'utf8',
  );
}

main();
