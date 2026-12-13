"""
Build a storm-gauge table for the upper Texas coast (BEE 4310 final project).

One row per (tropical cyclone, tide gauge) pair where the storm passed within
MAX_DIST_KM of the gauge. Outcome `exceeded` = 1 if the hourly water level topped
the NOAA minor flood threshold within +/- WINDOW_H hours of closest approach.

Data: IBTrACS v04r01 (North Atlantic) and the NOAA CO-OPS APIs. Times are UTC,
heights are meters on station datum (STND), so levels and thresholds match.

Usage:  pip install pandas numpy requests
        python build_storm_gauge_table.py
Downloads are cached in ./cache, so a rerun resumes where it stopped.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

# Houston/Galveston gauges plus neighbors (needed for spatial variation).
STATIONS = [
    "8771450",  # Galveston Pier 21
    "8771341",  # Galveston Bay Entrance, North Jetty
    "8771013",  # Eagle Point
    "8770613",  # Morgans Point
    "8770777",  # Manchester (Houston Ship Channel)
    "8772447",  # Freeport
    "8770570",  # Sabine Pass North
    "8770475",  # Port Arthur
    "8768094",  # Calcasieu Pass, LA
    "8774770",  # Rockport
    "8772471",  # Freeport Harbor
    "8773701",  # Port O'Connor
    "8773767",  # Matagorda Bay Entrance Channel
    "8775237",  # Port Aransas
    "8775870",  # Bob Hall Pier, Corpus Christi
    # backups
    "8771972",  # San Luis Pass
    "8771486",  # Galveston Railroad Bridge
    "8773259",  # Port Lavaca
    "8773037",  # Seadrift
    "8775296",  # USS Lexington, Corpus Christi
    "8774230",  # Aransas Wildlife Refuge
]
START_YEAR, END_YEAR = 1980, 2023
MAX_DIST_KM = 500
WINDOW_H = 48
MIN_COVERAGE = 0.80   # needed before we trust a "no flood" outcome

CACHE = Path("cache")
IBTRACS_URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-"
               "climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv")
MDAPI = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations"
DATAAPI = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"


# ---------- storm tracks ----------
def load_tracks():
    path = CACHE / "ibtracs_NA.csv"
    if not path.exists():
        r = requests.get(IBTRACS_URL, timeout=600)
        r.raise_for_status()
        path.write_bytes(r.content)
    cols = ["SID", "SEASON", "NAME", "ISO_TIME", "LAT", "LON",
            "USA_WIND", "USA_PRES", "TRACK_TYPE"]
    # keep_default_na=False: otherwise basin/text "NA" is read as missing.
    # Row 1 after the header holds units, so skip it.
    df = pd.read_csv(path, usecols=cols, skiprows=[1], keep_default_na=False,
                     na_values=["", " "], low_memory=False)
    df = df[(df.TRACK_TYPE == "main") & df.SEASON.between(START_YEAR, END_YEAR)].copy()
    df["time"] = pd.to_datetime(df.ISO_TIME)
    for c in ["LAT", "LON", "USA_WIND", "USA_PRES"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def hourly_track(storm):
    """Interpolate one storm to hourly and add motion and intensification."""
    s = storm.set_index("time")[["LAT", "LON", "USA_WIND", "USA_PRES"]]
    s = s[~s.index.duplicated()].sort_index()
    grid = pd.date_range(s.index[0].ceil("h"), s.index[-1].floor("h"), freq="h")
    h = (s.reindex(s.index.union(grid))
          .interpolate(method="time", limit_area="inside")
          .reindex(grid))
    if len(h) < 7:
        return None
    # motion from positions 3 h before and after (one-sided at the ends)
    before = h[["LAT", "LON"]].shift(3).fillna(h[["LAT", "LON"]])
    after = h[["LAT", "LON"]].shift(-3).fillna(h[["LAT", "LON"]])
    t = h.index.to_series()
    hours = (t.shift(-3).fillna(t.iloc[-1]) - t.shift(3).fillna(t.iloc[0])
             ).dt.total_seconds() / 3600
    north = (after.LAT - before.LAT) * 111.2
    east = (after.LON - before.LON) * 111.2 * np.cos(np.radians(h.LAT))
    h["speed_kmh"] = np.hypot(east, north) / hours
    h["heading_deg"] = np.degrees(np.arctan2(east, north)) % 360
    h["dwind_24h_kt"] = h.USA_WIND - h.USA_WIND.shift(24)  # NaN if storm < 24 h old
    return h


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def closest_approach(h, st_lat, st_lon):
    """Storm characteristics at closest approach, or None if too far away."""
    d = haversine_km(h.LAT, h.LON, st_lat, st_lon)
    t0 = d.idxmin()
    p = h.loc[t0]
    if d[t0] > MAX_DIST_KM or pd.isna(p.USA_WIND):
        return None
    # is the gauge right (+1) or left (-1) of the direction of motion?
    east = (st_lon - p.LON) * np.cos(np.radians(p.LAT))
    north = st_lat - p.LAT
    hd = np.radians(p.heading_deg)
    side = 1 if east * np.cos(hd) - north * np.sin(hd) >= 0 else -1
    return {
        "time_closest": t0, "dist_km": d[t0], "signed_dist_km": side * d[t0],
        "right_of_track": int(side == 1), "wind_kt": p.USA_WIND,
        "pres_mb": p.USA_PRES, "dwind_24h_kt": p.dwind_24h_kt,
        "speed_kmh": p.speed_kmh, "heading_deg": p.heading_deg,
    }


# ---------- tide gauges ----------
def get_json(url, **params):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code < 500:
                return r.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Request failed: {url} {params}")


def station_info(sid):
    meta = get_json(f"{MDAPI}/{sid}.json")["stations"][0]
    levels = get_json(f"{MDAPI}/{sid}/floodlevels.json", units="metric")
    source = "nos_minor" if levels.get("nos_minor") is not None else "nws_minor"
    if levels.get(source) is None:
        return None
    return {"station": sid, "station_name": meta["name"],
            "st_lat": float(meta["lat"]), "st_lon": float(meta["lng"]),
            "threshold_m": float(levels[source]), "threshold_source": source}


def water_year(sid, year):
    """One calendar year of verified hourly levels (API limit is 1 year)."""
    path = CACHE / f"{sid}_{year}.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["time"])
    j = get_json(DATAAPI, station=sid, product="hourly_height", datum="STND",
                 units="metric", time_zone="gmt", format="json",
                 application="BEE4310", begin_date=f"{year}0101",
                 end_date=f"{year}1231")
    if "data" not in j:
        message = j.get("error", {}).get("message", str(j))
        if "No data" not in message:
            raise RuntimeError(f"{sid} {year}: {message}")
    df = pd.DataFrame(j.get("data", []), columns=["t", "v"])
    df = pd.DataFrame({"time": pd.to_datetime(df.t),
                       "level_m": pd.to_numeric(df.v, errors="coerce")})
    df.to_csv(path, index=False)
    return df


def outcome(levels, t0, threshold):
    """Peak level, data coverage and flood flag around closest approach."""
    half = pd.Timedelta(hours=WINDOW_H)
    w = levels[levels.time.between(t0 - half, t0 + half)].dropna()
    coverage = len(w) / (2 * WINDOW_H + 1)
    peak = w.level_m.max() if len(w) else np.nan
    if peak > threshold:
        flag = 1            # an observed flood counts even if the record has gaps
    elif coverage >= MIN_COVERAGE:
        flag = 0
    else:
        flag = np.nan       # unknown, e.g. gauge offline or destroyed
    return {"peak_m": peak, "coverage": coverage, "exceeded": flag}


# ---------- assemble ----------
def main():
    CACHE.mkdir(exist_ok=True)
    storms = []
    for sid, g in load_tracks().groupby("SID"):
        if not g.USA_WIND.max() >= 34:   # tropical storm strength or higher
            continue
        h = hourly_track(g)
        if h is not None:
            first = g.sort_values("time").iloc[0]
            storms.append(({"SID": sid, "name": first.NAME, "season": first.SEASON,
                            "genesis_lat": first.LAT, "genesis_lon": first.LON}, h))

    rows = []
    for station in STATIONS:
        try:
            info = station_info(station)
        except (RuntimeError, KeyError, IndexError) as err:
            print(f"{station}: metadata unavailable, skipped ({err})")
            continue
        if info is None:
            print(f"{station}: no minor flood threshold, skipped")
            continue
        print(f"{station} {info['station_name']} ...", flush=True)
        for meta, h in storms:
            c = closest_approach(h, info["st_lat"], info["st_lon"])
            if c is None:
                continue
            half = pd.Timedelta(hours=WINDOW_H)
            years = sorted({(c["time_closest"] - half).year,
                            (c["time_closest"] + half).year})
            levels = pd.concat([water_year(station, y) for y in years])
            rows.append({**meta, **info, **c,
                         **outcome(levels, c["time_closest"], info["threshold_m"])})

    table = pd.DataFrame(rows)
    table["heading_sin"] = np.sin(np.radians(table.heading_deg))
    table["heading_cos"] = np.cos(np.radians(table.heading_deg))

    known = table.dropna(subset=["exceeded"])
    known.to_csv("storm_gauge_table.csv", index=False)
    table[table.exceeded.isna()].to_csv("unknown_outcomes.csv", index=False)

    summary = known.groupby("station_name").agg(
        first_year=("season", "min"), storms=("SID", "count"), floods=("exceeded", "sum"))
    print("\n", summary)
    print(f"\nRows: {len(known)}  floods: {int(known.exceeded.sum())}  "
          f"storms: {known.SID.nunique()}  unknown: {len(table) - len(known)}")


if __name__ == "__main__":
    main()