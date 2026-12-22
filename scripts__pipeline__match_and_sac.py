"""Match 2025 adsb.lol cruise points to hourly ERA5 and evaluate SAF-blend contrail conditions.

For each point: pressure from barometric (pressure) altitude via ISA, ERA5 T and q
interpolated linearly in time, log-pressure, lat and lon. Then Schmidt-Appleman
criterion (blend-specific EI_H2O, LHV) and ice supersaturation.

Usage: python3 -I match_and_sac.py <month 01..12>
Writes ./work/points_<month>.parquet
"""
import glob, sys, warnings
import numpy as np, pandas as pd, xarray as xr
from scipy.interpolate import RegularGridInterpolator
from pycontrails.core.fuel import SAFBlend
from pycontrails.models import sac
from pycontrails.physics import thermo

warnings.filterwarnings("ignore")
ETA, RHI_ADJ, CP, EPS = 0.35, 0.97, 1004.0, 0.622
BLENDS = [0, 1, 5, 10, 30, 50, 100]
FUELS = {b: SAFBlend(pct_blend=b) for b in BLENDS}
AIRLINE = {"UAE": "Emirates", "ETD": "Etihad", "FDB": "flydubai", "ABY": "Air Arabia",
           "QTR": "Qatar Airways", "SVA": "Saudia", "THY": "Turkish", "IGO": "IndiGo"}


def isa_pressure_pa(alt_ft):
    h = np.asarray(alt_ft, float) * 0.3048
    p_trop = 101325.0 * (1 - 2.25577e-5 * np.minimum(h, 11000.0)) ** 5.25588
    return np.where(h <= 11000.0, p_trop, 22632.06 * np.exp(-(h - 11000.0) / 6341.62))


def load_day(day):
    """ERA5 t,q for one day plus 00 UTC of the next day if available."""
    import datetime as _dt
    d0 = _dt.date(*map(int, day.split(".")))
    files = [f"./data/era5_2025/daily/pl_d{d0:%Y%m%d}.nc"]
    nxt = f"./data/era5_2025/daily/pl_d{d0 + _dt.timedelta(days=1):%Y%m%d}.nc"
    import os
    if not os.path.exists(files[0]):
        return None
    parts = [xr.open_dataset(files[0])[["t", "q"]]]
    if os.path.exists(nxt):
        parts.append(xr.open_dataset(nxt)[["t", "q"]].isel(valid_time=[0]))
    return xr.concat(parts, dim="valid_time").sortby("latitude").sortby("pressure_level").load()


def main(month):
    out = []
    for f in sorted(glob.glob(f"./data/adsb_days/2025.{month}.*.parquet")):
        day = f.split("/")[-1][:10]
        ds = load_day(day)
        if ds is None:
            continue
        t_axis = ds.valid_time.values.astype("datetime64[s]").astype(np.int64).astype(float)
        lp_axis = np.log(ds.pressure_level.values.astype(float) * 100)
        grid = (t_axis, lp_axis, ds.latitude.values.astype(float), ds.longitude.values.astype(float))
        interp = {v: RegularGridInterpolator(grid, ds[v].transpose("valid_time", "pressure_level", "latitude", "longitude").values,
                                             bounds_error=False, fill_value=np.nan) for v in ("t", "q")}
        d = pd.read_parquet(f)
        d = d.sort_values(["icao", "time"])
        dt = d.groupby("icao").time.diff(-1).abs().fillna(60).clip(upper=300)
        d["dist_km"] = (d.gs_kt.fillna(470) * 1.852 * dt / 3600).astype("float32")
        d["p_pa"] = isa_pressure_pa(d.alt_ft)
        d = d[(d.p_pa <= 40000) & (d.p_pa >= 15000)].copy()
        pts = np.column_stack([d.time.values.astype(float), np.log(d.p_pa.values), d.lat.values, d.lon.values])
        d["T"], d["q"] = interp["t"](pts), interp["q"](pts)
        d = d[np.isfinite(d["T"]) & np.isfinite(d["q"])]
        T, q, p = d["T"].values, d["q"].values, d.p_pa.values
        e = q * p / (EPS + (1 - EPS) * q)
        rhi, rhw = e / thermo.e_sat_ice(T), e / thermo.e_sat_liquid(T)
        d["rhi"] = rhi.astype("float32")
        for tag, f_ in (("raw", 1.0), ("adj", 1 / RHI_ADJ)):
            d[f"issr_{tag}"] = rhi * f_ >= 1
            for b, fu in FUELS.items():
                G = fu.ei_h2o * CP * p / (EPS * fu.q_fuel * (1 - ETA))
                ok = (rhw * f_) > sac.rh_critical_sac(T, sac.T_sat_liquid(G), G)
                if tag == "raw":
                    d[f"sac_{b}"] = ok
                d[f"pc_{tag}_{b}"] = ok & (rhi * f_ >= 1)
        d["date"] = day
        out.append(d)
    if not out:
        print(month, "no days ready"); return
    df = pd.concat(out, ignore_index=True)
    df["airline"] = df.callsign.fillna("").str[:3].map(AIRLINE).fillna("Other")
    df.to_parquet(f"./work/points_{month}.parquet", index=False)
    print(month, "days", df.date.nunique(), "points", len(df), "persistent(raw,0%)", round(100 * df.pc_raw_0.mean(), 3), "%")


if __name__ == "__main__":
    main(sys.argv[1])
