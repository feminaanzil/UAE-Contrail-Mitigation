"""Items 2 and 4 (no met data needed).

2) Real cruise altitude distributions (>= FL250) by airline and aircraft type, 2025,
   compared with the levels assigned in the 2022 waypoint dataset.
4) Schmidt-Appleman threshold temperature at ice saturation, per flight level and SAF blend.
"""
import glob, warnings
import numpy as np, pandas as pd
from pycontrails.core.fuel import SAFBlend
from pycontrails.models import sac
from pycontrails.physics import thermo

warnings.filterwarnings("ignore")
AIRLINE = {"UAE": "Emirates", "ETD": "Etihad", "FDB": "flydubai", "ABY": "Air Arabia"}
d = pd.concat([pd.read_parquet(f, columns=["time", "alt_ft", "callsign", "type", "icao"])
               for f in sorted(glob.glob("./data/adsb_days/*.parquet"))])
d = d[d.alt_ft >= 25000]
d["airline"] = d.callsign.fillna("").str[:3].map(AIRLINE)
u = d.dropna(subset=["airline"])

# --- 2) altitude profile
q = lambda s, p: s.quantile(p)
alt = (u.groupby(["airline", "type"]).alt_ft
       .agg(points="size", p10=lambda s: q(s, .1), median="median", p90=lambda s: q(s, .9))
       .query("points >= 2000").round(-2).reset_index())
alt.to_csv("./work/cruise_altitudes_by_type.csv", index=False)
u = u.assign(FL=(u.alt_ft / 1000).round().astype(int) * 10)
fl_share = (u.groupby("airline").FL.value_counts(normalize=True).mul(100).round(1)
            .unstack(fill_value=0))
fl_share.to_csv("./work/cruise_FL_share_by_airline.csv")
print(alt.to_string())

# --- 4) threshold temperature at ice saturation vs FL and blend
def isa_p(ft):
    h = ft * 0.3048
    return np.where(h <= 11000, 101325 * (1 - 2.25577e-5 * np.minimum(h, 11000)) ** 5.25588,
                    22632.06 * np.exp(-(h - 11000) / 6341.62))

ETA, CP, EPS = 0.35, 1004.0, 0.622
rows = []
for FL in range(250, 431, 10):
    p = float(isa_p(FL * 100))
    rec = {"FL": FL, "p_hPa": round(p / 100, 1)}
    for b in [0, 1, 10, 50, 100]:
        fu = SAFBlend(pct_blend=b)
        G = fu.ei_h2o * CP * p / (EPS * fu.q_fuel * (1 - ETA))
        Tsl = float(sac.T_sat_liquid(np.array([G]))[0]); T = 220.0
        for _ in range(60):
            rhw = float(thermo.e_sat_ice(np.array([T]))[0] / thermo.e_sat_liquid(np.array([T]))[0])
            T = float(sac.T_critical_sac(np.array([Tsl]), np.array([rhw]), np.array([G]))[0])
        rec[f"Tcrit_{b}_C"] = round(T - 273.15, 2)
    rows.append(rec)
th = pd.DataFrame(rows)
for b in [1, 10, 50, 100]:
    th[f"dT_{b}"] = (th[f"Tcrit_{b}_C"] - th["Tcrit_0_C"]).round(3)
th.to_csv("./work/sac_threshold_by_FL.csv", index=False)
print(th.to_string())
