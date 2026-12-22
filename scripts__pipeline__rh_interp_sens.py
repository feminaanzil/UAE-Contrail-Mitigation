"""Sensitivity: interpolate relative humidity (RHi) directly instead of specific humidity. Month given as arg."""
import glob, sys, warnings, numpy as np, pandas as pd, xarray as xr
from scipy.interpolate import RegularGridInterpolator
sys.path.insert(0, "./work")
from match_and_sac import isa_pressure_pa, load_day, FUELS, CP, EPS, ETA
from pycontrails.models import sac
from pycontrails.physics import thermo
warnings.filterwarnings("ignore")
UAE = ["UAE", "ETD", "FDB", "ABY"]; m = sys.argv[1]; acc = {k: 0.0 for k in ("km", "q0", "q100", "r0", "r100", "iq", "ir")}
for f in sorted(glob.glob(f"./data/adsb_days/2025.{m}.*.parquet")):
    ds = load_day(f.split("/")[-1][:10])
    if ds is None: continue
    T4 = ds.t.transpose("valid_time", "pressure_level", "latitude", "longitude").values
    Q4 = ds.q.transpose("valid_time", "pressure_level", "latitude", "longitude").values
    p4 = (ds.pressure_level.values * 100.0)[None, :, None, None]
    R4 = (Q4 * p4 / (EPS + (1 - EPS) * Q4)) / thermo.e_sat_ice(T4)
    grid = (ds.valid_time.values.astype("datetime64[s]").astype(np.int64).astype(float), np.log(ds.pressure_level.values * 100.0),
            ds.latitude.values.astype(float), ds.longitude.values.astype(float))
    d = pd.read_parquet(f); d = d[d.callsign.fillna("").str[:3].isin(UAE)].sort_values(["icao", "time"])
    dt = d.groupby("icao").time.diff(-1).abs().fillna(60).clip(upper=300); d["km"] = d.gs_kt.fillna(470) * 1.852 * dt / 3600
    d["p"] = isa_pressure_pa(d.alt_ft); d = d[(d.p <= 40000) & (d.p >= 15000)]
    pts = np.column_stack([d.time.values.astype(float), np.log(d.p.values), d.lat.values, d.lon.values])
    T = RegularGridInterpolator(grid, T4, bounds_error=False, fill_value=np.nan)(pts)
    q = RegularGridInterpolator(grid, Q4, bounds_error=False, fill_value=np.nan)(pts)
    rhi_r = RegularGridInterpolator(grid, R4, bounds_error=False, fill_value=np.nan)(pts)
    ok = np.isfinite(T) & np.isfinite(q); T, q, rhi_r, p, km = T[ok], q[ok], rhi_r[ok], d.p.values[ok], d.km.values[ok]
    e_q = q * p / (EPS + (1 - EPS) * q); rhi_q = e_q / thermo.e_sat_ice(T)
    for tag, rhi in (("q", rhi_q), ("r", rhi_r)):
        rhw = rhi * thermo.e_sat_ice(T) / thermo.e_sat_liquid(T)
        acc["i" + tag] += (km * (rhi >= 1)).sum()
        for b in (0, 100):
            fu = FUELS[b]; G = fu.ei_h2o * CP * p / (EPS * fu.q_fuel * (1 - ETA))
            pc = (rhw > sac.rh_critical_sac(T, sac.T_sat_liquid(G), G)) & (rhi >= 1)
            acc[f"{tag}{b}"] += (km * pc).sum()
    acc["km"] += km.sum()
k = acc["km"]
print(m, "| ISSR q-interp %.2f%% r-interp %.2f%%" % (100 * acc["iq"] / k, 100 * acc["ir"] / k),
      "| persistent q: %.3f -> %.3f (%+.1f%%)" % (100 * acc["q0"] / k, 100 * acc["q100"] / k, 100 * (acc["q100"] / acc["q0"] - 1)),
      "| r: %.3f -> %.3f (%+.1f%%)" % (100 * acc["r0"] / k, 100 * acc["r100"] / k, 100 * (acc["r100"] / acc["r0"] - 1)))
