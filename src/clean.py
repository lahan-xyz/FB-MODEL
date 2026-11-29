"""Unify raw CSVs (two schemas) into one tidy matches.csv.

Odds policy: we use CLOSING odds because they are the sharp benchmark
and the only universally-available odds across N1 / NOR / SWZ.

Priority: PSC* (Pinnacle closing) > B365C* > AvgC* > MaxC*.
N1 additionally exposes opening odds (PS*) -> we keep those as open_*.
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent / 'data' / 'raw'
OUT = Path(__file__).resolve().parent / 'data' / 'processed'
OUT.mkdir(parents=True, exist_ok=True)

CLOSE = (
    ['PSCH', 'PSCD', 'PSCA'],
    ['B365CH', 'B365CD', 'B365CA'],
    ['AvgCH', 'AvgCD', 'AvgCA'],
    ['MaxCH', 'MaxCD', 'MaxCA'],
)
OPEN_N1 = (
    ['PSH', 'PSD', 'PSA'],
    ['B365H', 'B365D', 'B365A'],
    ['AvgH', 'AvgD', 'AvgA'],
)


def find(df, candidates):
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None


def first_numeric(df, cols):
    """First column from cols that has numeric data; NaN otherwise."""
    for c in cols:
        col = find(df, [c])
        if col:
            s = pd.to_numeric(df[col], errors='coerce')
            if s.notna().any():
                return s
    return pd.Series(np.nan, index=df.index)


def parse_date(s):
    for fmt in ('%d/%m/%Y', '%d/%m/%y', '%Y-%m-%d'):
        try:
            return pd.to_datetime(s, format=fmt, errors='coerce')
        except Exception:
            continue
    return pd.to_datetime(s, errors='coerce')


def pick_close_odds(df):
    out = pd.DataFrame(index=df.index)
    # closing: prefer Pinnacle across all sets, fall back to B365/Avg/Max
    for tag, col_tuples in [
        ('home_odds', [t[0] for t in CLOSE]),
        ('draw_odds', [t[1] for t in CLOSE]),
        ('away_odds', [t[2] for t in CLOSE]),
    ]:
        out[tag] = first_numeric(df, col_tuples)
    return out


def pick_open_odds_n1(df):
    out = pd.DataFrame(index=df.index)
    for tag, col_tuples in [
        ('home_open', [t[0] for t in OPEN_N1]),
        ('draw_open', [t[1] for t in OPEN_N1]),
        ('away_open', [t[2] for t in OPEN_N1]),
    ]:
        out[tag] = first_numeric(df, col_tuples)
    return out


def normalize_split_year(df, season):
    """N1 files: one season per file, FTHG/FTAG, PSH/PSCH columns."""
    out = pd.DataFrame()
    out['date'] = parse_date(df[find(df, ['Date'])])
    out['home_team'] = df[find(df, ['HomeTeam', 'Home'])]
    out['away_team'] = df[find(df, ['AwayTeam', 'Away'])]
    out['home_goals'] = pd.to_numeric(df[find(df, ['FTHG', 'HG'])], errors='coerce')
    out['away_goals'] = pd.to_numeric(df[find(df, ['FTAG', 'AG'])], errors='coerce')
    out = pd.concat([out, pick_close_odds(df), pick_open_odds_n1(df)], axis=1)
    out['season'] = season
    return out


def normalize_calendar_year(df):
    """NOR/SWZ: all seasons in one file, HG/AG, PSCH column, Season col."""
    out = pd.DataFrame()
    out['date'] = parse_date(df[find(df, ['Date'])])
    out['home_team'] = df[find(df, ['Home', 'HomeTeam'])]
    out['away_team'] = df[find(df, ['Away', 'AwayTeam'])]
    out['home_goals'] = pd.to_numeric(df[find(df, ['HG', 'FTHG'])], errors='coerce')
    out['away_goals'] = pd.to_numeric(df[find(df, ['AG', 'FTAG'])], errors='coerce')
    out = pd.concat([out, pick_close_odds(df)], axis=1)
    # No opening odds in NOR/SWZ
    for c in ['home_open', 'draw_open', 'away_open']:
        out[c] = np.nan
    # Season normalization: "2020/2021" -> "2020-21", "2021" -> "2021"
    scol = find(df, ['Season'])
    if scol:
        def norm(s):
            m = re.match(r'(\d{4})[/-](\d{2,4})', str(s))
            return f'{m.group(1)}-{m.group(2)[-2:]}' if m else str(s)
        out['season'] = df[scol].map(norm)
    else:
        out['season'] = np.nan
    return out


def season_end_year(s):
    s = str(s)
    if '-' in s:
        tail = s.split('-')[1]
        return int('20' + tail) if len(tail) == 2 else int(tail)
    try:
        return int(s)
    except Exception:
        return np.nan


def main():
    frames = []
    for path in sorted(RAW.glob('N1_*.csv')):
        code = path.stem.split('_')[1]
        season = f'20{code[:2]}-{code[2:]}' if len(code) == 4 else code
        df = pd.read_csv(path, encoding='utf-8-sig')
        df.columns = [c.strip() for c in df.columns]
        out = normalize_split_year(df, season)
        out['league'] = 'Eredivisie'
        frames.append(out)
        print(f'N1 {season}: {len(df)} rows')

    for code, name in [('NOR', 'Eliteserien'), ('SWZ', 'SwissSuperLeague')]:
        path = RAW / f'{code}_all.csv'
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding='utf-8-sig')
        df.columns = [c.strip() for c in df.columns]
        out = normalize_calendar_year(df)
        out['league'] = name
        frames.append(out)
        seasons = sorted(out['season'].dropna().unique())
        print(f'{code}: {len(df)} rows, seasons={seasons}')

    m = pd.concat(frames, ignore_index=True)
    print(f'\nConcatenated: {len(m)} rows')

    # coverage report BEFORE filter
    print('\nClosing-odds coverage (before filter):')
    for lg, g in m.groupby('league'):
        cov = g[['home_odds', 'draw_odds', 'away_odds']].notna().all(axis=1).mean()
        print(f'  {lg:<18} {cov*100:5.1f}%  (n={len(g)})')

    # filter -- goals are required; odds are optional
    before = len(m)
    m = m.dropna(subset=['date', 'home_goals', 'away_goals'])

    # flag which rows have usable 1X2 odds (for downstream betting analyses);
    # do NOT drop the rest -- Dixon-Coles only needs date/teams/goals
    has_odds = ((m['home_odds'] > 1) &
                (m['draw_odds'] > 1) &
                (m['away_odds'] > 1))
    m['has_odds'] = has_odds

    # fair probs computed only where odds exist; NaN elsewhere
    inv = 1.0 / m[['home_odds', 'draw_odds', 'away_odds']].where(has_odds).values
    s = inv.sum(axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        fair = np.where(has_odds.values[:, None], inv / s, np.nan)
    m['mkt_p_home'] = fair[:, 0]
    m['mkt_p_draw'] = fair[:, 1]
    m['mkt_p_away'] = fair[:, 2]
    m['overround']  = np.where(has_odds.values, s[:, 0] - 1.0, np.nan)

    n_no_odds = int((~has_odds).sum())
    print(f'\nAfter filter: {len(m)} rows  '
          f'(goals-only kept: {n_no_odds}, with odds: {int(has_odds.sum())})')


    m['season_end_year'] = m['season'].apply(season_end_year)
    m = m.sort_values(['league', 'date']).reset_index(drop=True)
    m.to_csv(OUT / 'matches.csv', index=False)

    print(f'\nWrote {OUT / "matches.csv"}')
    print('\nSummary by league:')
    print(m.groupby('league').agg(
        n=('date', 'size'),
        start=('date', 'min'),
        end=('date', 'max'),
        seasons=('season', 'nunique'),
        overround_mean=('overround', 'mean'),
        open_odds_cov=('home_open', lambda x: x.notna().mean()),
    ).round(3).to_string())


if __name__ == '__main__':
    main()
