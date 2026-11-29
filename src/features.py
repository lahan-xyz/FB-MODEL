"""Walk-forward Elo + rolling form + rest days. All as-of kickoff (no future info)."""
from pathlib import Path
import numpy as np
import pandas as pd

IN = (Path(__file__).resolve().parent / 'data' / 'processed' / 'matches.csv')
OUT = (Path(__file__).resolve().parent / 'data' / 'processed' / 'features.csv')

ELO_START = 1500.0
ELO_K = 20.0
ELO_HFA = 60.0
FORM_WINDOWS = [5, 10]


def gd_mult(gd):
    gd = abs(int(gd))
    if gd <= 1: return 1.0
    if gd == 2: return 1.5
    return (11 + gd) / 8.0


def main():
    df = pd.read_csv(IN, parse_dates=['date']).sort_values(['league', 'date']).reset_index(drop=True)
    rows = []

    for league, g in df.groupby('league', sort=False):
        g = g.sort_values('date').reset_index(drop=True)
        elo, history, last = {}, {}, {}

        for _, r in g.iterrows():
            h, a = r['home_team'], r['away_team']
            eh, ea = elo.get(h, ELO_START), elo.get(a, ELO_START)

            def rest(t):
                return (r['date'] - last[t]).days if t in last else np.nan

            def form(t, n):
                hist = history.get(t, [])
                if len(hist) < n: return np.nan
                pts = [3 if x[1] == 'W' else (1 if x[1] == 'D' else 0) for x in hist[-n:]]
                return float(np.mean(pts))

            def avg(t, n, idx):
                hist = history.get(t, [])
                if len(hist) < n: return np.nan
                return float(np.mean([x[idx] for x in hist[-n:]]))

            row = {
                'date': r['date'], 'league': league, 'season': r['season'],
                'season_end_year': r['season_end_year'],
                'home_team': h, 'away_team': a,
                'home_goals': r['home_goals'], 'away_goals': r['away_goals'],
                'home_odds': r['home_odds'], 'draw_odds': r['draw_odds'], 'away_odds': r['away_odds'],
                'mkt_p_home': r['mkt_p_home'], 'mkt_p_draw': r['mkt_p_draw'], 'mkt_p_away': r['mkt_p_away'],
                'overround': r['overround'],
                'elo_home': eh, 'elo_away': ea,
                'elo_diff': eh - ea, 'elo_diff_hfa': eh - ea + ELO_HFA,
                'h_rest': rest(h), 'a_rest': rest(a),
            }
            for w in FORM_WINDOWS:
                row[f'h_form{w}'] = form(h, w)
                row[f'a_form{w}'] = form(a, w)
            row['h_gf5'] = avg(h, 5, 2); row['h_ga5'] = avg(h, 5, 3)
            row['a_gf5'] = avg(a, 5, 2); row['a_ga5'] = avg(a, 5, 3)
            row['h_games'] = len(history.get(h, []))
            row['a_games'] = len(history.get(a, []))
            rows.append(row)

            # post-match updates
            exp_h = 1.0 / (1 + 10 ** (-(eh - ea + ELO_HFA) / 400))
            gd = int(r['home_goals']) - int(r['away_goals'])
            if gd > 0: act, rh, ra = 1.0, 'W', 'L'
            elif gd < 0: act, rh, ra = 0.0, 'L', 'W'
            else: act, rh, ra = 0.5, 'D', 'D'
            k = ELO_K * gd_mult(gd)
            elo[h] = eh + k * (act - exp_h)
            elo[a] = ea + k * (exp_h - act)
            history.setdefault(h, []).append((r['date'], rh, r['home_goals'], r['away_goals']))
            history.setdefault(a, []).append((r['date'], ra, r['away_goals'], r['home_goals']))
            last[h] = r['date']; last[a] = r['date']

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f'Wrote {OUT} ({len(out)} rows, {len(out.columns)} cols)')
    print('\nCoverage (non-null %):')
    for c in ['h_rest', 'a_rest', 'h_form5', 'h_form10', 'elo_diff', 'h_gf5']:
        print(f'  {c:<10} {out[c].notna().mean()*100:5.1f}%')
    print('\nBy league:')
    print(out.groupby('league').size().to_string())


if __name__ == '__main__':
    main()
