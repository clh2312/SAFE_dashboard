"""
build_geo.py - ONE-TIME / occasional script that builds the map geometry the dashboard needs, so the deployed app never needs
geopandas or GDAL (like convert_shapefile.py did for the Cincinnati neighborhoods).

    pip install geopandas requests          (local machine only; NOT needed by the deployed app)
    python build_geo.py                     # builds anything that is missing
    python build_geo.py --force             # rebuild everything

Outputs (all small, committed to the repo):
  data/geo/states_view.csv            state_fips, abbr, name, lat, lon, zoom      (map centre and zoom for each state)
  data/geo/tracts/<ss>.geojson.gz     simplified census-tract polygons per state (Census cartographic boundaries 2023, 1:500k);
                                      only tracts present in data/tracts_latest.csv.gz are kept when that file exists
  data/geo/cities_xy.csv              place_geoid, lat, lon    for the cities in data/cities_monthly.csv   (Census Gazetteer)
  data/geo/msas_xy.csv                cbsa_code, lat, lon      population-weighted centre of each metro area's tracts
                                      (needs data/tracts_latest.csv.gz)
Run it again after the dashboard data files (from notebook 91_dashboard_export) are in data/, so the tract files are filtered
to the modelled tracts and the city / metro locations are produced.
"""
import argparse
import gzip
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd
import requests

try:                                   # use the operating system's certificate store (corporate proxies)
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

import geopandas as gpd
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
GEO = os.path.join(DATA, "geo")
CACHE = os.path.join(os.environ.get("TEMP", "/tmp"), "safe_geo_cache")

STATE_FIPS = {  # 50 states + DC (Puerto Rico is not modelled)
    "01": ("AL", "Alabama"), "02": ("AK", "Alaska"), "04": ("AZ", "Arizona"), "05": ("AR", "Arkansas"), "06": ("CA", "California"),
    "08": ("CO", "Colorado"), "09": ("CT", "Connecticut"), "10": ("DE", "Delaware"), "11": ("DC", "District of Columbia"),
    "12": ("FL", "Florida"), "13": ("GA", "Georgia"), "15": ("HI", "Hawaii"), "16": ("ID", "Idaho"), "17": ("IL", "Illinois"),
    "18": ("IN", "Indiana"), "19": ("IA", "Iowa"), "20": ("KS", "Kansas"), "21": ("KY", "Kentucky"), "22": ("LA", "Louisiana"),
    "23": ("ME", "Maine"), "24": ("MD", "Maryland"), "25": ("MA", "Massachusetts"), "26": ("MI", "Michigan"), "27": ("MN", "Minnesota"),
    "28": ("MS", "Mississippi"), "29": ("MO", "Missouri"), "30": ("MT", "Montana"), "31": ("NE", "Nebraska"), "32": ("NV", "Nevada"),
    "33": ("NH", "New Hampshire"), "34": ("NJ", "New Jersey"), "35": ("NM", "New Mexico"), "36": ("NY", "New York"),
    "37": ("NC", "North Carolina"), "38": ("ND", "North Dakota"), "39": ("OH", "Ohio"), "40": ("OK", "Oklahoma"), "41": ("OR", "Oregon"),
    "42": ("PA", "Pennsylvania"), "44": ("RI", "Rhode Island"), "45": ("SC", "South Carolina"), "46": ("SD", "South Dakota"),
    "47": ("TN", "Tennessee"), "48": ("TX", "Texas"), "49": ("UT", "Utah"), "50": ("VT", "Vermont"), "51": ("VA", "Virginia"),
    "53": ("WA", "Washington"), "54": ("WV", "West Virginia"), "55": ("WI", "Wisconsin"), "56": ("WY", "Wyoming"),
}
VIEW_OVERRIDES = {"02": (64.0, -152.0, 3.0), "15": (20.7, -157.0, 6.2)}   # Alaska / Hawaii: fixed view (islands, antimeridian)
SIMPLIFY_DEG = 0.001                                                         # ~100 m
BASE = "https://www2.census.gov/geo/tiger/GENZ2023/shp"
GAZ = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_place_national.zip"


def download(url: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, os.path.basename(url))
    if not os.path.exists(path):
        print(f"  downloading {os.path.basename(url)} ...")
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    return path


def build_states_view(force: bool):
    out = os.path.join(GEO, "states_view.csv")
    if os.path.exists(out) and not force:
        return
    g = gpd.read_file(f"zip://{download(f'{BASE}/cb_2023_us_state_20m.zip')}").to_crs(4326)
    rows = []
    for fips, (abbr, name) in STATE_FIPS.items():
        if fips in VIEW_OVERRIDES:
            lat, lon, zoom = VIEW_OVERRIDES[fips]
        else:
            minx, miny, maxx, maxy = g[g["STATEFP"] == fips].total_bounds
            lat, lon = (miny + maxy) / 2, (minx + maxx) / 2
            dx, dy = max(maxx - minx, 0.05), max(maxy - miny, 0.05)
            zoom = float(np.clip(min(np.log2(630 / dx), np.log2(380 / dy)) - 0.3, 3.0, 9.5))
        rows.append((fips, abbr, name, round(lat, 4), round(lon, 4), round(zoom, 2)))
    pd.DataFrame(rows, columns=["state_fips", "abbr", "name", "lat", "lon", "zoom"]).to_csv(out, index=False)
    print(f"states_view.csv: {len(rows)} states")


def modelled_tracts():
    p = os.path.join(DATA, "tracts_latest.csv.gz")
    if os.path.exists(p):
        return set(pd.read_csv(p, dtype={"tract_geoid": str}, usecols=["tract_geoid"])["tract_geoid"])
    return None


def build_tracts(force: bool, keep: set | None):
    os.makedirs(os.path.join(GEO, "tracts"), exist_ok=True)
    centroids = []
    total = 0
    for fips in STATE_FIPS:
        out = os.path.join(GEO, "tracts", f"{fips}.geojson.gz")
        g = gpd.read_file(f"zip://{download(f'{BASE}/cb_2023_{fips}_tract_500k.zip')}").to_crs(4326)[["GEOID", "geometry"]]
        if keep is not None:
            g = g[g["GEOID"].isin(keep)]
        c = g.copy()
        c["geometry"] = c.geometry.representative_point()
        centroids.append(pd.DataFrame({"tract_geoid": c["GEOID"], "lat": c.geometry.y, "lon": c.geometry.x}))
        if os.path.exists(out) and not force and keep is None:
            total += os.path.getsize(out)
            continue
        g["geometry"] = g.geometry.simplify(SIMPLIFY_DEG, preserve_topology=True).apply(lambda s: shapely.set_precision(s, 0.0001))
        text = json.dumps(json.loads(g.to_json(drop_id=True)), separators=(",", ":")).encode("utf-8")
        with gzip.open(out, "wb", compresslevel=9) as f:
            f.write(text)
        total += os.path.getsize(out)
        print(f"  tracts/{fips}.geojson.gz  {len(g):>5} tracts  {os.path.getsize(out) / 1e6:.2f} MB")
    print(f"tract geometry total: {total / 1e6:.1f} MB")
    return pd.concat(centroids, ignore_index=True)


def build_cities_xy(force: bool):
    cities_file = os.path.join(DATA, "cities_monthly.csv")
    out = os.path.join(GEO, "cities_xy.csv")
    if not os.path.exists(cities_file):
        print("cities_xy.csv skipped: data/cities_monthly.csv not found yet (run notebook 91_dashboard_export, then this script again)")
        return
    if os.path.exists(out) and not force:
        return
    wanted = set(pd.read_csv(cities_file, dtype={"place_geoid": str}, usecols=["place_geoid"])["place_geoid"])
    with zipfile.ZipFile(io.BytesIO(open(download(GAZ), "rb").read())) as z:
        gaz = pd.read_csv(z.open(z.namelist()[0]), sep="\t", dtype={"GEOID": str})
    gaz.columns = [c.strip() for c in gaz.columns]
    xy = gaz[gaz["GEOID"].isin(wanted)][["GEOID", "INTPTLAT", "INTPTLONG"]].rename(columns={"GEOID": "place_geoid", "INTPTLAT": "lat", "INTPTLONG": "lon"})
    xy.to_csv(out, index=False)
    print(f"cities_xy.csv: {len(xy)} of {len(wanted)} cities located")


def build_msas_xy(centroids: pd.DataFrame, force: bool):
    p = os.path.join(DATA, "tracts_latest.csv.gz")
    out = os.path.join(GEO, "msas_xy.csv")
    if not os.path.exists(p):
        print("msas_xy.csv skipped: data/tracts_latest.csv.gz not found yet")
        return
    if os.path.exists(out) and not force:
        return
    t = pd.read_csv(p, dtype={"tract_geoid": str, "cbsa_code": str}, usecols=["tract_geoid", "cbsa_code", "population"])
    m = t.merge(centroids, on="tract_geoid")
    w = m["population"].clip(lower=1)
    m["wl"], m["wo"] = m["lat"] * w, m["lon"] * w
    g = m.groupby("cbsa_code").agg(wl=("wl", "sum"), wo=("wo", "sum"), w=("population", lambda s: s.clip(lower=1).sum()))
    xy = pd.DataFrame({"cbsa_code": g.index, "lat": (g.wl / g.w).round(4).values, "lon": (g.wo / g.w).round(4).values})
    xy.to_csv(out, index=False)
    print(f"msas_xy.csv: {len(xy)} metro areas located")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild everything")
    a = ap.parse_args()
    os.makedirs(GEO, exist_ok=True)
    keep = modelled_tracts()
    print("modelled-tract filter:", "ON (data/tracts_latest.csv.gz found)" if keep is not None else "OFF (all tracts)")
    build_states_view(a.force)
    cent = build_tracts(a.force, keep)
    build_cities_xy(a.force)
    build_msas_xy(cent, a.force)
    print("done")
