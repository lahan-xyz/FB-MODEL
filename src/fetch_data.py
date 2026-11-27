"""Download match results + closing odds from football-data.co.uk.

Two URL schemes:
  N1  (Eredivisie)         : mmz4281/<YYZZ>/N1.csv   (one file per season)
  NOR (Eliteserien)        : new/NOR.csv             (one file, all seasons)
  SWZ (Swiss Super League) : new/SWZ.csv             (one file, all seasons)

Correct YYZZ codes:
  2020-21 -> 2021
  2021-22 -> 2122
  2022-23 -> 2223
  2023-24 -> 2324
  2024-25 -> 2425
"""
from pathlib import Path
import requests

BASE = 'https://www.football-data.co.uk'
CACHE = Path('src/data/raw')
CACHE.mkdir(parents=True, exist_ok=True)

# browser-like UA — the site blocks custom agents intermittently
HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Linux; Android 14) AppleWebKit/537.36 '
        '(KHTML, like Gecko) Chrome/120.0 Mobile Safari/537.36'
    ),
    'Accept': 'text/csv,text/plain,*/*',
}

# league -> (scheme, seasons)
LEAGUES = {
    'N1':  ('seasonal', ['2021', '2122', '2223', '2324', '2425']),
    'NOR': ('single',   None),
    'SWZ': ('single',   None),
}

LABEL = {'N1': 'Eredivisie', 'NOR': 'Eliteserien', 'SWZ': 'SwissSuperLeague'}


def fetch(url: str, out: Path) -> bool:
    if out.exists() and out.stat().st_size > 1000:
        print(f'  cached ({out.stat().st_size} B)')
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=30, allow_redirects=True)
        print(f'  GET {url} -> {r.status_code}, {len(r.content)} B')
        if r.status_code == 200 and len(r.content) > 1000:
            out.write_bytes(r.content)
            return True
    except Exception as e:
        print(f'  ERROR: {type(e).__name__}: {e}')
    return False


def main():
    ok, fail = 0, 0
    for div, (scheme, seasons) in LEAGUES.items():
        print(f'\n[{LABEL[div]} / {div}]')
        if scheme == 'seasonal':
            for code in seasons:
                out = CACHE / f'{div}_{code}.csv'
                url = f'{BASE}/mmz4281/{code}/{div}.csv'
                print(f'  {code}:', end=' ')
                (ok if fetch(url, out) else fail).__class__  # no-op
                if fetch(url, out): ok += 1
                else: fail += 1
        else:
            out = CACHE / f'{div}_all.csv'
            url = f'{BASE}/new/{div}.csv'
            print(f'  all seasons:', end=' ')
            if fetch(url, out): ok += 1
            else: fail += 1

    print(f'\nDone: {ok} ok, {fail} failed')
    print(f'Files in {CACHE.resolve()}')


if __name__ == '__main__':
    main()
