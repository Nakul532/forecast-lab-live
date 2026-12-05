"""Structured point-in-time evidence tests (offline)."""

import pytest

from forecastlab import config, leakage, noaa, structured
from forecastlab.structured import DAY_MS, date_ms

T0 = date_ms("2026-08-21") + 3 * 3600 * 1000        # 2026-08-21 03:00 UTC


def market(q="Will a hurricane make landfall in the continental U.S. before October 1, 2026?"):
    return {"id": "m1", "question": q}


HURDAT = """AL092024, HELENE, 3,
20240926, 1800,  , HU, 28.5N,  84.0W, 120,
20240927, 0310, L, HU, 30.0N,  83.9W, 120,
20240927, 1200,  , TS, 34.0N,  83.0W, 40,
AL032025, CANARY, 2,
20250701, 0000,  , HU, 27.0N,  80.0W, 100,
20250702, 0000, L, HU, 27.5N,  80.3W, 100,
AL012026, CANARY2, 1,
20260601, 0000, L, HU, 29.0N,  90.0W, 100,
"""


class FakeText:
    def __init__(self, files):
        self.files, self.calls = files, []

    def get_text(self, path, params=None, use_cache=True):
        self.calls.append(path)
        from forecastlab.http import FetchError
        if path not in self.files:
            raise FetchError(f"HTTP 404 for {path}")
        return self.files[path]


# ---- the generic gate

def test_filter_before_drops_values_at_or_after_t():
    item = {"values": [{"observed_ms": T0 - 1}, {"observed_ms": T0}, {"observed_ms": T0 + DAY_MS}]}
    assert [v["observed_ms"] for v in structured.filter_before(item, T0)["values"]] == [T0 - 1]


def test_model_input_rejects_value_observed_at_t():
    rec = leakage.build_model_input(market(), T0, 0.5, [])
    rec["data"].append({"id": "S1", "source": "x", "label": "x", "unit": "x",
                        "values": [{"date": "2026-08-21", "value": 1, "observed": leakage.iso(T0)}]})
    with pytest.raises(leakage.LeakageError):
        leakage.check_model_input(rec, T0)


def test_model_input_rejects_vintage_at_t():
    """ALFRED-style vintages (not wired in yet) must also be strictly before t."""
    rec = leakage.build_model_input(market(), T0, 0.5, [])
    rec["data"].append({"id": "S1", "source": "x", "label": "x", "unit": "x", "vintage": leakage.iso(T0),
                        "values": [{"date": "2026-07-01", "value": 1, "observed": leakage.iso(T0 - DAY_MS)}]})
    with pytest.raises(leakage.LeakageError):
        leakage.check_model_input(rec, T0)


def test_build_model_input_filters_future_values_and_vintages():
    good = {"id": "S1", "source": "x", "label": "x", "unit": "x", "vintage_ms": None,
            "values": [{"date": "a", "value": 1, "observed_ms": T0 - 1},
                       {"date": "b", "value": 999, "observed_ms": T0}]}
    late = {**good, "id": "S2", "vintage_ms": T0}
    rec = leakage.build_model_input(market(), T0, 0.5, [], [], [good, late])
    assert [d["id"] for d in rec["data"]] == ["S1"]
    assert [v["value"] for v in rec["data"][0]["values"]] == [1]
    assert structured.vintage_date_for(T0) == "2026-08-20"


# ---- HURDAT2 climatology

def test_hurdat_uses_only_seasons_before_t_year():
    api = FakeText({config.HURDAT2_ATLANTIC_FILE: HURDAT})
    item = noaa.hurricane_climatology(api, T0)
    seasons = [v["date"] for v in item["values"]]
    assert seasons == ["2024", "2025"]              # 2026 (the season being forecast) is excluded
    assert all(v["observed_ms"] < T0 for v in item["values"])


def test_hurdat_mid_season_excludes_current_season_even_if_in_file():
    t = date_ms("2025-08-22")
    item = noaa.hurricane_climatology(FakeText({config.HURDAT2_ATLANTIC_FILE: HURDAT}), t)
    assert [v["date"] for v in item["values"]] == ["2024"]
    assert "CANARY" not in str(item)


def test_hurdat_landfall_parsing_and_conus_box():
    s = noaa.parse_hurdat2(HURDAT)
    assert s[2024] == {"first_hurricane": "09-26", "first_conus_hurricane_landfall": "09-27",
                       "hurricanes": 1, "conus_hurricane_landfalls": 1}
    assert noaa.in_conus(26.7, -82.2)            # Ian, SW Florida
    assert not noaa.in_conus(25.0, -77.5)        # Bahamas
    assert not noaa.in_conus(23.0, -97.8)        # Mexico


# ---- SPC tornado reports

def test_spc_uses_only_report_days_final_before_t():
    t = date_ms("2025-06-15") + 9 * 3600 * 1000  # 09:00 UTC: report day 06-14 ends 06-15 12:00 UTC
    csv = "Time,F_Scale,Location,County,State,Lat,Lon,Comments\n1200,UNK,X,Y,KS,38,-98,c\n"
    files = {f"/2506{d:02d}_rpts_torn.csv": csv for d in range(1, 16)}
    files.update({f"/2505{d:02d}_rpts_torn.csv": csv for d in range(1, 32)})
    item = noaa.tornado_reports(FakeText(files), t)
    dates = [v["date"] for v in item["values"]]
    assert dates[-1] == "2025-06-13" and "2025-06-14" not in dates
    assert all(v["observed_ms"] < t for v in item["values"]) and item["values"][0]["value"] == 1


def test_routing_by_question_text():
    q = "Number of tornadoes in the U.S. in June 2025 exceeds average?"
    assert [s["series"] for s in structured.match_series(q, structured.ROUTES)] == ["spc-tornado"]
    assert structured.match_series("Bitcoin below 105K in August?", structured.ROUTES) == []
