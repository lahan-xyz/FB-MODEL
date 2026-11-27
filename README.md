# FB-MODEL

A walk-forward football forecasting pipeline built around a **Dixon-Coles
Poisson model with low-score correction**, focused on **goal prediction** —
expected goals, score matrices, top-scoreline probabilities, and derived
markets (Over/Under, BTTS).

Covers three leagues via football-data.co.uk and FotMob:

- Eredivisie
- Eliteserien (Norway)
- Swiss Super League

## Quick start

    cd src
    python fetch_data.py     # download historical results (first run only)
    python clean.py          # unify raw CSVs -> matches.csv
    python features.py       # as-of-kickoff features -> features.csv
    python predict_fixtures.py

`predict_fixtures.py` fits (or loads cached) the model, fetches the current
fixture list from football-data.co.uk and FotMob, and writes:

- `data/processed/prediction_logs.json` — machine-readable
- `data/processed/prediction_logs.txt`  — human-readable

Subsequent runs skip the refit (model cached to `data/processed/dc_model.pkl`
and invalidated when `features.csv` changes). Pass `--no-cache` to force a
refit.

## Example output

    2026-11-29 13:30  Feyenoord vs Ajax
      Expected goals:  Feyenoord 2.03  --  Ajax 1.24
      Match:           home 55.2%   draw 22.1%   away 22.7%
      Over 2.5:        63.4%     BTTS: 62.0%
      Most likely:     1-1 (9.9%)   2-1 (9.7%)   2-0 (7.8%)   1-0 (7.4%)   3-1 (6.6%)

Everything is derived from the same score matrix — the H/D/A, Over/Under,
and BTTS probabilities are internally consistent with the expected-goals
numbers above.

## How it works

1. `fetch_data.py` — download historical results + closing odds
   (football-data.co.uk) into `data/raw/`
2. `clean.py` — unify two raw schemas into `data/processed/matches.csv`,
   with closing odds priority Pinnacle > Bet365 > Avg > Max
3. `features.py` — build as-of-kickoff features (Elo, rolling form,
   rest days, market-implied probabilities) into `features.csv`
4. `dixon_coles.py` — the model. Fits time-decayed attack/defense ratings
   and home advantage via MLE with the classic rho low-score correction.
   Exposes `predict_goals`, `predict_score_matrix`, `predict_scoreline`.
5. `predict_fixtures.py` — fits on the full history, fetches current
   fixtures (football-data.co.uk for N1, FotMob for NOR/SWZ), writes
   predictions.

## What the model finds

Goal prediction, walk-forward evaluated against two baselines on 2,101 test
predictions across 9 league-year splits:

| Model | Home RMSE | Away RMSE | Beats league-avg baseline | Beats 5-match-trailing |
|---|---|---|---|---|
| Dixon-Coles | 1.31 | 1.15 | **8 of 9 splits** | **9 of 9 splits** |
| League-average | 1.37 | 1.18 | — | — |
| 5-match trailing | 1.44 | 1.26 | — | — |

Calibration is clean: mean bias ≈ +0.016 home / −0.009 away goals over
2,101 predictions, against a mean of ~1.3 goals per side. The model is
competitive with the published Dixon-Coles benchmark.

## What the model does NOT find

We tested the model's edge on **Over/Under 2.5 goals** against Pinnacle
closing lines on Eredivisie (the only covered league whose raw files expose
O/U odds — see "Caveats" below).

Through six independent tests — log-loss vs market, calibration deciles,
market/model blend-weight fitting, EV-threshold betting simulation, an
inverted strategy that bets against the model's confident calls, and a
time-decay half-life sweep — **we found no positive betting edge at any
threshold**.

The headline numbers:

- 482 flat bets at EV ≥ 5% → ROI **−0.39%** (indistinguishable from margin)
- EV ≥ 10% filter → ROI **−4.74%** (tighter filters got *worse*, not better)
- Market/model blend weight `w*` *declined* with training size (0.81 in 2023
  with 738 training matches → 0.39 in 2025 with 1,376). The model converges
  on the market as it learns, it does not diverge above it.
- Passive-Under strategy (bet Under every time the model says Over 2.5):
  **−6.5%** aggregate ROI. The market is efficient even where our model is
  systematically biased.

This is the *expected* result. Betting markets at Pinnacle are highly
efficient, and a Dixon-Coles model trained on results history alone has no
information advantage over a bookmaker with team news, injuries, weather,
and price flow. The honest conclusion is that the model is **a good goal
predictor, not a profitable betting tool** on this data.

The exploratory scripts that produced these results are kept in `src/` for
anyone who wants to reproduce them or try the same tests on a different
dataset — see `backtest_markets.py`, `blend_check.py`, `inverted_test.py`,
`sweep_halflife.py`.

## Caveats

- **Odds coverage is asymmetric.** football-data.co.uk's NOR and SWZ
  historical CSVs are in an "additional leagues" format with no O/U or AH
  columns. Live fixtures for those leagues come from FotMob, but historical
  betting odds are only available for Eredivisie in this data source.
- **Fixture horizon is 14 days** for FotMob-sourced leagues. Eredivisie
  coverage from football-data.co.uk is usually the next round only.
- **Sofascore integration is present but disabled** (`SOFASCORE_ENABLED = False`
  in `fixtures_extra.py`). Its scheduled-events endpoint 403s on many
  networks even with curl_cffi Chrome TLS impersonation. FotMob works.
- **Unseen teams** (newly promoted, or a name not covered by `TEAM_ALIASES`)
  fall back to a neutral 1/3 prior and are flagged `[!]` in the output.

## Layout

    src/
      fetch_data.py          download historical CSVs
      clean.py               unify to matches.csv
      features.py            build features.csv
      dixon_coles.py         the model
      predict_fixtures.py    fetch fixtures + write prediction_logs.*
      fixtures_extra.py      FotMob/Sofascore fixture source for NOR/SWZ

      # Backtest / evaluation
      backtest.py            walk-forward H/D/A evaluation
      backtest_goals.py      walk-forward goal-prediction evaluation
      calibration.py         calibration curves for goal predictions
      backtest_markets.py    walk-forward O/U 2.5 evaluation
      blend_check.py         market/model blend weight analysis
      inverted_test.py       anti-strategy check on O/U 2.5
      sweep_halflife.py      half-life sensitivity sweep
      calibrated_model.py    feature-stacked variant (did not help)
      backtest_calibrated.py calibration stacking backtest
      backtest_scaling.py    scaling calibration backtest

    data/
      raw/                   downloaded CSVs (gitignored)
      processed/             derived CSVs, model pickle, prediction logs (gitignored)

## Requirements

    pip install -r requirements.txt

Tested on Python 3.11–3.14 (Termux / Android), Linux, macOS.

## License

MIT — see `LICENSE`.
