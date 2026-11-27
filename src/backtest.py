"""Walk-forward backtest: Dixon-Coles vs closing line.
Reports log-loss, accuracy, and flat-bet ROI at closing odds."""
from pathlib import Path
import numpy as np
import pandas as pd
from dixon_coles import DixonColes

IN = Path('src/data/processed/features.csv')
OUT = Path('src/data/processed/backtest.csv')
BETS_OUT = Path('src/data/processed/bets.csv')

TEST_YEARS = [2023, 2024, 2025]
MIN_EV = 0.05  # only bet if expected value > 5% over stake


def outcome_idx(row):
    if row['home_goals'] > row['away_goals']: return 0
    if row['home_goals'] == row['away_goals']: return 1
    return 2


def main():
    df = pd.read_csv(IN, parse_dates=['date'])
    df['actual'] = df.apply(outcome_idx, axis=1)
    all_results, all_bets = [], []

    for league, g in df.groupby('league', sort=False):
        g = g.sort_values('date').reset_index(drop=True)
        print(f'\n=== {league} ===  (seasons: {sorted(g["season"].unique())})')

        for ty in TEST_YEARS:
            train = g[g['season_end_year'] < ty].reset_index(drop=True)
            test = g[g['season_end_year'] == ty].reset_index(drop=True)
            if len(train) < 100 or len(test) < 30:
                print(f'  {ty}: skipped (train={len(train)}, test={len(test)})')
                continue

            model = DixonColes().fit(train)
            preds = np.array([model.predict(r['home_team'], r['away_team'])
                              for _, r in test.iterrows()])

            actual = test['actual'].values
            p_model = preds[np.arange(len(test)), actual]
            mkt = test[['mkt_p_home', 'mkt_p_draw', 'mkt_p_away']].values
            p_mkt = mkt[np.arange(len(test)), actual]

            ll_m = float(-np.log(np.clip(p_model, 1e-9, None)).mean())
            ll_k = float(-np.log(np.clip(p_mkt, 1e-9, None)).mean())
            acc_m = float((preds.argmax(axis=1) == actual).mean())
            acc_k = float((mkt.argmax(axis=1) == actual).mean())

            # betting sim: bet home or away only, never draw (draws are hard to price)
            n_bets, profit = 0, 0.0
            for i, (_, r) in enumerate(test.iterrows()):
                for idx, side in [(0, 'home'), (2, 'away')]:
                    odds = r[f'{side}_odds']
                    ev = preds[i, idx] * odds - 1.0
                    if ev > MIN_EV:
                        n_bets += 1
                        won = (actual[i] == idx)
                        ret = odds - 1 if won else -1.0
                        profit += ret
                        all_bets.append({
                            'league': league, 'season': r['season'], 'date': r['date'],
                            'home': r['home_team'], 'away': r['away_team'],
                            'side': side, 'odds': odds,
                            'p_model': preds[i, idx], 'p_implied': 1.0 / odds,
                            'ev': ev, 'won': won, 'ret': ret,
                        })
                        break
            roi = profit / n_bets if n_bets else 0.0

            print(f'  {ty}: n={len(test):4d}  '
                  f'LL {ll_m:.4f} vs {ll_k:.4f} (Δ {ll_m - ll_k:+.4f})  '
                  f'acc {acc_m:.3f} vs {acc_k:.3f}  '
                  f'bets {n_bets:3d}, ROI {roi:+.3f}  converged={model.converged}')
            all_results.append({
                'league': league, 'test_year': ty,
                'n_train': len(train), 'n_test': len(test),
                'll_model': ll_m, 'll_market': ll_k, 'll_diff': ll_m - ll_k,
                'acc_model': acc_m, 'acc_market': acc_k,
                'n_bets': n_bets, 'roi': roi,
            })

    if not all_results:
        print('\nNo seasons tested — not enough data.')
        return

    res = pd.DataFrame(all_results)
    res.to_csv(OUT, index=False)
    print(f'\nWrote {OUT}')

    if all_bets:
        pd.DataFrame(all_bets).to_csv(BETS_OUT, index=False)
        print(f'Wrote {BETS_OUT} ({len(all_bets)} bets)')

    print('\n=== Per league (averaged over test years) ===')
    print(res.groupby('league')[[
        'll_model', 'll_market', 'll_diff',
        'acc_model', 'acc_market', 'n_bets', 'roi',
    ]].mean().round(4).to_string())


if __name__ == '__main__':
    main()
