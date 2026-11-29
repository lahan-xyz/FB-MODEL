"""
Download historical results from football-data.co.uk.

Policy:
  - Eredivisie: one file per season, code = "YYZZ" (e.g. "2627" = 2026-27).
      * Finished seasons: skip if file already exists on disk.
      * Current season:   ALWAYS re-download (results accumulate weekly).
  - NOR / SWZ: single "all seasons" file each -- always re-download.

Current season is derived from today's date (July boundary, standard
European football calendar).
"""
import time
import urllib.request
from datetime import date
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
UA = "Mozilla/5.0 (compatible; FB-MODEL/1.0)"

# How far back to go for Eredivisie. Increase to deepen history.
EREDIVISIE_START_YEAR = 2020

N1_URL     = "https://www.football-data.co.uk/mmz4281/{code}/N1.csv"
ALL_URL    = "https://www.football-data.co.uk/new/{code}.csv"
ALL_CODES  = ["NOR", "SWZ"]


def current_season_start_year(today=None):
    """Season start year: if month >= 7 we're in {this_year}, else {this_year-1}.
    E.g. Nov 2026 -> 2026 (2026-27 season). Mar 2026 -> 2025 (2025-26 season)."""
    d = today or date.today()
    return d.year if d.month >= 7 else d.year - 1


def season_code(start_year):
    """2026 -> '2627'."""
    return str(start_year)[-2:] + str(start_year + 1)[-2:]


def _fetch(url, path, force):
    if path.exists() and path.stat().st_size > 0 and not force:
        print("  skip " + path.name + " (exists)")
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        if len(data) < 500:
            print("  WARN " + path.name + " tiny (" + str(len(data)) + " bytes)")
            return False
        path.write_bytes(data)
        print("  ok   " + path.name + " (" + str(len(data)) + " bytes)")
        return True
    except Exception as e:
        print("  FAIL " + path.name + ": " + type(e).__name__ + ": " + str(e))
        return False


def main():
    today = date.today()
    cur_start = current_season_start_year(today)
    cur_code = season_code(cur_start)
    print("Today: " + today.isoformat() + "  |  current season: " +
          str(cur_start) + "-" + str((cur_start + 1) % 100).zfill(2) +
          "  (code " + cur_code + ")")
    print()

    print("Eredivisie (" + str(EREDIVISIE_START_YEAR) + "-" +
          str((cur_start + 1) % 100).zfill(2) + "):")
    for y in range(EREDIVISIE_START_YEAR, cur_start + 1):
        code = season_code(y)
        force = (code == cur_code)          # current season -> always refresh
        _fetch(N1_URL.format(code=code), RAW / ("N1_" + code + ".csv"), force)
        time.sleep(0.4)

    print()
    print("NOR / SWZ (all-seasons files, always refreshed):")
    for code in ALL_CODES:
        _fetch(ALL_URL.format(code=code), RAW / (code + "_all.csv"), True)
        time.sleep(0.4)

    print()
    print("Files in " + str(RAW) + ":")
    for p in sorted(RAW.glob("*.csv")):
        print("  " + p.name + ": " + str(p.stat().st_size) + " bytes")


if __name__ == "__main__":
    main()
