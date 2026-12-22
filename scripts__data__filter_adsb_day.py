"""Filter one extracted adsb.lol day to cruise-level points inside the study region.

Usage: python3 -I process_day.py <traces_dir> <out_parquet>
Keeps points with lat 10-40N, lon 30-70E, barometric altitude >= 20,000 ft,
thinned to at most one point per aircraft per 60 s.
"""
import gzip, os, sys
import orjson
from multiprocessing import Pool
import pandas as pd

LAT0, LAT1, LON0, LON1, ALT_MIN, STEP = 10.0, 40.0, 30.0, 70.0, 20000, 60


def scan(path):
    try:
        raw = open(path, "rb").read()
        try:
            raw = gzip.decompress(raw)
        except OSError:
            pass
        d = orjson.loads(raw)
    except Exception:
        return None
    t0, out, cs, last_t = d.get("timestamp", 0), [], None, -1e18
    for p in d.get("trace", []):
        if len(p) > 8 and isinstance(p[8], dict) and p[8].get("flight"):
            cs = p[8]["flight"].strip()
        lat, lon, alt = p[1], p[2], p[3]
        if not isinstance(alt, (int, float)) or alt < ALT_MIN:
            continue
        if not (LAT0 <= lat <= LAT1 and LON0 <= lon <= LON1):
            continue
        t = t0 + p[0]
        if t - last_t < STEP:
            continue
        last_t = t
        out.append((t, lat, lon, alt, p[10] if len(p) > 10 else None, p[4], p[5], cs))
    if not out:
        return None
    meta = (d.get("icao"), d.get("r"), d.get("t"))
    return [r + meta for r in out]


def main(root, out):
    files = [os.path.join(dp, f) for dp, _, fs in os.walk(root) for f in fs]
    rows = []
    with Pool(2) as pool:
        for r in pool.imap_unordered(scan, files, chunksize=200):
            if r is not None:
                rows.extend(r)
    df = pd.DataFrame(rows, columns=["time", "lat", "lon", "alt_ft", "alt_geom_ft", "gs_kt", "track_deg",
                                     "callsign", "icao", "reg", "type"])
    df["callsign"] = df.groupby("icao")["callsign"].transform(lambda s: s.bfill().ffill())
    for c in ("alt_geom_ft", "gs_kt", "track_deg"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    df["lat"], df["lon"] = df.lat.astype("float32"), df.lon.astype("float32")
    df.to_parquet(out, index=False)
    print(out, "files", len(files), "aircraft", df.icao.nunique(), "points", len(df))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
