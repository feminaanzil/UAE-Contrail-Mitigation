"""Fuel burn and nvPM (soot) number emissions for UAE-airline flights in 2025, per SAF blend.

Uses real adsb.lol cruise tracks (>=20,000 ft, inside 10-40N 30-70E), pycontrails PS
aircraft performance model and ICAO EDB nvPM data. No met data: ISA temperature and
ground speed as true airspeed (no wind). Covers only the in-region cruise portion.

Usage: python3 -I fleet_emissions.py  -> analysis2025/fleet_emissions_flights.parquet
"""
import glob, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
from pycontrails import Flight
from pycontrails.core.fuel import SAFBlend
from pycontrails.models.ps_model import PSFlight
from pycontrails.models.emissions import Emissions
from pycontrails.physics import units

warnings.filterwarnings("ignore")
BLENDS = [0, 1, 10, 50, 100]
AIRLINES = {"UAE": "Emirates", "ETD": "Etihad", "FDB": "flydubai", "ABY": "Air Arabia"}


def day_flights(path):
    d = pd.read_parquet(path)
    d = d[d.callsign.fillna("").str[:3].isin(AIRLINES)].sort_values(["icao", "time"])
    d["seg"] = (d.groupby("icao").time.diff().fillna(0) > 3600).groupby(d.icao).cumsum()
    return d


def run_day(path):
    day = path.split("/")[-1][:10]
    d = day_flights(path)
    ps, em = PSFlight(), Emissions()
    rows = []
    for (icao, seg), g in d.groupby(["icao", "seg"]):
        if len(g) < 10:
            continue
        typ = g.type.iloc[0]
        if not isinstance(typ, str):
            continue
        base = pd.DataFrame({"longitude": g.lon.values.astype(float), "latitude": g.lat.values.astype(float),
                             "altitude_ft": g.alt_ft.values.astype(float),
                             "time": pd.to_datetime(g.time.values, unit="s")})
        for b in BLENDS:
            try:
                fl = Flight(base.copy(), aircraft_type=typ, fuel=SAFBlend(pct_blend=b)).resample_and_fill("1min")
                fl["air_temperature"] = units.m_to_T_isa(fl.altitude)
                fl["true_airspeed"] = fl.segment_groundspeed()
                fl["specific_humidity"] = np.full(len(fl), 1e-5)   # dry cruise air; only affects NOx correction
                fl["true_airspeed"] = np.where(np.isfinite(fl["true_airspeed"]), fl["true_airspeed"], 240.0)
                fl = ps.eval(fl)
                fl = em.eval(fl)
                fb = fl["fuel_burn"]
                rows.append(dict(day=day, icao=icao, seg=int(seg), callsign=g.callsign.iloc[0],
                                 airline=AIRLINES[g.callsign.iloc[0][:3]], type=typ, blend=b,
                                 engine=fl.attrs.get("engine_name"), minutes=len(fl.dataframe),
                                 median_alt_ft=float(np.median(fl.altitude_ft)),
                                 fuel_kg=float(np.nansum(fb)),
                                 nvpm_n=float(np.nansum(fl["nvpm_ei_n"] * fb)),
                                 nvpm_ei_n_mean=float(np.nanmean(fl["nvpm_ei_n"])),
                                 thrust_mean=float(np.nanmean(fl["thrust_setting"])) if "thrust_setting" in fl else np.nan))
            except Exception as e:
                rows.append(dict(day=day, icao=icao, seg=int(seg), type=typ, blend=b, error=str(e)[:120]))
    return rows


if __name__ == "__main__":
    files = sorted(glob.glob("./data/adsb_days/*.parquet"))
    rows = []
    with Pool(2) as pool:
        for r in pool.imap_unordered(run_day, files):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_parquet("./work/fleet_emissions_flights.parquet", index=False)
    print("rows", len(df), "errors", int(df.get("error", pd.Series(dtype=str)).notna().sum()))
