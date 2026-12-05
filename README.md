# Token Launch Radar v5

[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/trimokunn-collab/token-launch-radar-v5/rank.svg)](https://make.fun/bounty/token-radar-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/trimokunn-collab/token-launch-radar-v5/reward.svg)](https://make.fun/bounty/token-radar-01?utm_source=github&utm_medium=readme&utm_campaign=token-radar-01)

Which pre-token protocols are worth farming? Token Launch Radar v5 ranks
the 198 pre-token protocols in the sealed DefiLlama snapshot (2026-11-14)
by implied value = TVL × fitted multiple × token odds, and prices an
8-step farm plan for each one.

## Measured accuracy (nested tests)

Every ridge penalty is re-tuned inside each training fold, so these
numbers already include the cost of tuning. A term joins a model only
when **both** held-out tests improve.

| Model | Test | v5 | Baseline |
|---|---|---|---|
| Value (95 traded tokens) | walk-forward median miss | ×2.66 | ×5.40 flat multiple |
| Value | leave-one-out median miss | ×3.08 | ×5.00 flat |
| Odds (442 peers) | walk-forward Brier | 0.205 | 0.330 base rate |
| Odds | 10-fold Brier | 0.183 | 0.248 base rate |
| P10–P90 range | coverage, stated 80% | 85% walk-forward | 78% expanding check |

New in v5: a **family-size term** for the odds model — the log count of
peers sharing a protocol's family key, counted inside each training fold
during validation and over all peers at deployment. Adding it cut
walk-forward Brier 0.219 → 0.205 and 10-fold 0.193 → 0.183, and improved
the symbol-null peer subset (the peers most like the ranked targets)
0.232 → 0.185. Value age and chain-count terms and odds age×size were
tested under the same dual rule and rejected; every tested term is
printed with its numbers on the dashboard.

## How it works

- **Value if a token launches** — ridge regression of log(market cap /
  TVL) on a quadratic size curve, category effects and ridge-shrunk
  7-day growth, fitted on the snapshot's 95 traded tokens.
- **Token odds** — ridge logistic model over 442 peer protocols: age,
  size curve, growth, family size, family effect, category effect.
- **Ranges** — conformal order statistics of walk-forward residuals;
  measured coverage prints next to the stated rate.
- **Farm economics** — each plan nets the expected drop plus a stated
  yield on parked capital against per-step fees and the ticket's
  capital cost, per hour; FARM pays ≥ $25/h under the shipped scenario.
  Bootstrap rank ranges (80 refits) show how much of the order is noise.

The dashboard recomputes the whole board in the browser from the packed
coefficients in `data.js` and verifies its FNV-1a checksum against
`board.json` on the page. Scenario controls (ticket, drop share,
horizon, FARM bar) recompute verdicts live.

## Run

```sh
node main.ts --input <snapshot.json> --output <output-dir>
```

Writes `board.json`, `dashboard/` (index.html, style.css, app.js,
data.js), `screenshots/`, and `dossier.json` via the vendored
`buildDossier`. Deterministic: two runs produce byte-identical output.
Runtime ~40 s. Node 22+, standard library only.

## License

MIT — see `LICENSE`.
