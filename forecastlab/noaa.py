"""NOAA point-in-time structured evidence (public domain, US government).

Two sources, chosen by fixed regexes on the question text (structured.py):

1. HURDAT2 (NHC Atlantic best-track) -> hurricane-season climatology.
   For a forecast at t in calendar year Y, only seasons BEFORE Y are used
   (the last CLIMATOLOGY_SEASONS of them). The current season is never used:
   its best-track data is published after the season, i.e. after t.
   Each season's values are "observed" at 1 Jan of the following year.
   Known limit: NHC occasionally reanalyses old seasons; the file in use is
   today's version (revised Sep 2026 for 1971-75, outside our 30-season span).

2. SPC preliminary storm reports -> daily US tornado report counts.
   SPC's report day D runs 12:00 UTC on D to 11:59 UTC on D+1, so a day's
   count is final at D+1 12:00 UTC; only days final strictly before t are used.
   Known limit: these are preliminary reports (not the final Storm Data),
   and the daily file is today's copy; SPC rarely edits them after a few days.

Each value carries observed_ms; structured.filter_before drops anything at or after t.
"""

from datetime import datetime, timezone

from . import config
from .http import Client, FetchError, RateLimited
from .structured import DAY_MS, LOOKBACK_DAYS, date_ms, item_id, utc_date

HURDAT_SOURCE = "NOAA NHC HURDAT2 (Atlantic)"
SPC_SOURCE = "NOAA SPC preliminary storm reports"


# ------------------------------------------------------------ HURDAT2

def in_conus(lat: float, lon: float) -> bool:
    """Rough continental-US box for landfall points (excludes the Bahamas and Mexico)."""
    if not (24.4 <= lat <= 47.5 and -97.6 <= lon <= -66.9):
        return False
    if lat < 27.4 and lon > -79.9:      # Bahamas
        return False
    if lat < 25.9 and lon < -97.1:      # Mexico, south of Brownsville
        return False
    return True


def _coord(s: str) -> float:
    s = s.strip()
    v = float(s[:-1])
    return -v if s[-1] in "SW" else v


def parse_hurdat2(text: str) -> dict[int, dict]:
    """Season -> {first_hurricane, first_conus_hurricane_landfall, hurricanes, conus_hurricane_landfalls}."""
    seasons: dict[int, dict] = {}
    storm, hu, landed = None, False, False
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0][:2].isalpha():          # header: AL092022, IAN, 41,
            storm, hu, landed = parts[0], False, False
            continue
        if storm is None or len(parts) < 6 or not parts[0].isdigit():
            continue
        day, rec, status = parts[0], parts[2], parts[3]
        season = int(storm[4:8])
        s = seasons.setdefault(season, {"first_hurricane": None, "first_conus_hurricane_landfall": None,
                                        "hurricanes": 0, "conus_hurricane_landfalls": 0})
        mmdd = f"{day[4:6]}-{day[6:8]}"
        if status == "HU":
            if not hu:
                hu = True
                s["hurricanes"] += 1
            if s["first_hurricane"] is None or mmdd < s["first_hurricane"]:
                s["first_hurricane"] = mmdd
            if rec == "L" and in_conus(_coord(parts[4]), _coord(parts[5])):
                if not landed:
                    landed = True
                    s["conus_hurricane_landfalls"] += 1
                if s["first_conus_hurricane_landfall"] is None or mmdd < s["first_conus_hurricane_landfall"]:
                    s["first_conus_hurricane_landfall"] = mmdd
    return seasons


def hurricane_climatology(client: Client, t_ms: int) -> dict:
    text = client.get_text(config.HURDAT2_ATLANTIC_FILE)
    seasons = parse_hurdat2(text)
    year_t = int(utc_date(t_ms)[:4])
    use = [y for y in sorted(seasons) if y < year_t][-config.CLIMATOLOGY_SEASONS:]
    values = [{"date": f"{y}", "value": seasons[y], "observed_ms": date_ms(f"{y + 1}-01-01")} for y in use]
    return {
        "id": item_id("hurdat2", "atlantic-seasons", t_ms), "source": HURDAT_SOURCE,
        "series": "atlantic-season-summary",
        "label": (f"Atlantic hurricane seasons {use[0]}-{use[-1]}: first hurricane date (MM-DD), first "
                  "continental-US hurricane landfall date (MM-DD, null if none), number of hurricanes, "
                  "number of hurricanes making continental-US landfall") if use else "no prior seasons",
        "unit": "per season", "url": config.NHC_HURDAT2_URL + config.HURDAT2_ATLANTIC_FILE,
        "license": "Public domain (NOAA/NWS)", "values": values, "vintage_ms": None,
    }


# ------------------------------------------------------------ SPC tornado reports

def spc_day_final_ms(d: str) -> int:
    """SPC report day d (12Z-12Z) is complete at 12:00 UTC on d+1."""
    return date_ms(d) + DAY_MS + 12 * 3600 * 1000


def count_reports(csv_text: str) -> int:
    lines = [l for l in csv_text.splitlines() if l.strip()]
    return sum(1 for l in lines[1:] if not l.startswith("Time,"))


def tornado_reports(client: Client, t_ms: int, days: int = LOOKBACK_DAYS) -> dict:
    values = []
    d_ms = date_ms(utc_date(t_ms)) - days * DAY_MS
    while True:
        d = utc_date(d_ms)
        final = spc_day_final_ms(d)
        if final >= t_ms:
            break
        yymmdd = d[2:4] + d[5:7] + d[8:10]
        try:
            text = client.get_text(f"/{yymmdd}_rpts_torn.csv")
            values.append({"date": d, "value": count_reports(text), "observed_ms": final})
        except RateLimited:
            raise
        except FetchError:
            values.append({"date": d, "value": None, "observed_ms": final})
        d_ms += DAY_MS
    return {
        "id": item_id("spc", "tornado-reports", t_ms), "source": SPC_SOURCE, "series": "us-tornado-reports-daily",
        "label": "Preliminary US tornado reports per SPC day (12 UTC to 12 UTC), last 30 complete days",
        "unit": "reports/day", "url": config.SPC_REPORTS_URL + "/",
        "license": "Public domain (NOAA/NWS)", "values": values, "vintage_ms": None,
    }
