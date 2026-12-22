"""CoCiP contrail energy forcing for Emirates and Etihad flights, one day at a time,
for several SAF blends.

Usage: python3 -I cocip_run.py <YYYY.MM.DD>
Writes ./work/cocip/<day>.parquet (one row per flight x blend)
"""
import sys, warnings, os
import numpy as np, pandas as pd, xarray as xr
from pycontrails import Flight, MetDataset
from pycontrails.core.fuel import SAFBlend
from pycontrails.core.met import standardize_variables
from pycontrails.models.cocip import Cocip
from pycontrails.models.ps_model import PSFlight
from pycontrails.models.humidity_scaling import ConstantHumidityScaling
from pycontrails.datalib.ecmwf import variables as ev
from pycontrails.core import met_var as mv

warnings.filterwarnings("ignore")
BLENDS = [0, 1, 10, 50, 100]
OUT = "./work/cocip"
os.makedirs(OUT, exist_ok=True)


def load_met(day):
    import datetime as _dt, os
    d0 = _dt.date(*map(int, day.split(".")))
    tags = [f"{d0:%Y%m%d}", f"{d0 + _dt.timedelta(days=1):%Y%m%d}"]
    D = "./data/era5_2025/daily"
    pl_f = [f"{D}/pl_d{t}.nc" for t in tags if os.path.exists(f"{D}/pl_d{t}.nc")]
    sl_f = [f"{D}/sl_d{t}.nc" for t in tags if os.path.exists(f"{D}/sl_d{t}.nc")]
    pl = xr.concat([xr.open_dataset(f) for f in pl_f], dim="valid_time").sortby("valid_time")
    pl = pl.rename(valid_time="time", pressure_level="level").sortby("latitude").sortby("level")
    pl = standardize_variables(pl, (mv.AirTemperature, mv.SpecificHumidity, mv.EastwardWind, mv.NorthwardWind,
                                    mv.VerticalVelocity, ev.SpecificCloudIceWaterContent))
    units = {"air_temperature": "K", "specific_humidity": "kg kg**-1", "eastward_wind": "m s**-1",
             "northward_wind": "m s**-1", "lagrangian_tendency_of_air_pressure": "Pa s**-1",
             "specific_cloud_ice_water_content": "kg kg**-1"}
    for v in pl.data_vars:
        pl[v].attrs.setdefault("units", units.get(v, ""))
    pl.attrs.update(provider="ECMWF", dataset="ERA5", product="reanalysis")
    sl = xr.concat([xr.open_dataset(f) for f in sl_f], dim="valid_time").sortby("valid_time")
    sl = sl.rename(valid_time="time").sortby("latitude").expand_dims(level=[-1])
    sl = standardize_variables(sl, (ev.TopNetSolarRadiation, ev.TopNetThermalRadiation))
    for v in sl.data_vars:
        sl[v].attrs["units"] = "J m**-2"
    sl.attrs.update(provider="ECMWF", dataset="ERA5", product="reanalysis")
    return MetDataset(pl.load()), MetDataset(sl.load()), len(pl_f) == 2


def flights_for_day(day, has_next=True):
    d = pd.read_parquet(f"./data/adsb_days/{day}.parquet")
    d = d[d.callsign.fillna("").str[:3].isin(["UAE", "ETD"])].sort_values(["icao", "time"])
    d["seg"] = (d.groupby("icao").time.diff().fillna(0) > 3600).groupby(d.icao).cumsum()
    t_end = pd.Timestamp(day.replace(".", "-")) + pd.Timedelta(hours=24 if has_next else 12)   # leave met time for contrail life
    flights = []
    for (icao, seg), g in d.groupby(["icao", "seg"]):
        if len(g) < 10 or not isinstance(g.type.iloc[0], str):
            continue
        df = pd.DataFrame({"longitude": g.lon.values.astype(float), "latitude": g.lat.values.astype(float),
                           "altitude_ft": g.alt_ft.values.astype(float),
                           "time": pd.to_datetime(g.time.values, unit="s")})
        df = df[df.time <= t_end]
        if len(df) < 10:
            continue
        flights.append((f"{icao}_{seg}", g.callsign.iloc[0], g.type.iloc[0], df))
    return flights


def main(day):
    met, rad, has_next = load_met(day)
    flights = flights_for_day(day, has_next)
    rows = []
    for b in BLENDS:
        fls = []
        for fid, cs, typ, df in flights:
            fl = Flight(df.copy(), flight_id=fid, aircraft_type=typ, callsign=cs, fuel=SAFBlend(pct_blend=b))
            fls.append(fl.resample_and_fill(freq="1min"))
        cocip = Cocip(met=met.copy(), rad=rad.copy(), aircraft_performance=PSFlight(),
                      humidity_scaling=ConstantHumidityScaling(rhi_adj=0.97),
                      process_emissions=True, max_age=np.timedelta64(12, "h"), verbose_outputs=False)
        res = cocip.eval(source=fls)
        for fl in res:
            df = fl.dataframe
            ef = np.nansum(df["ef"].values) if "ef" in df else 0.0
            sac = df["sac"].values if "sac" in df else np.zeros(len(df))
            per = df["persistent_1"].values if "persistent_1" in df else np.zeros(len(df))
            rows.append(dict(day=day, blend=b, flight_id=fl.attrs["flight_id"], callsign=fl.attrs["callsign"],
                             type=fl.attrs["aircraft_type"], n_wp=len(df), sac_frac=float(np.nanmean(sac == 1)),
                             persistent_frac=float(np.nanmean(per == 1)), ef_J=float(ef),
                             nvpm_ei_n=float(np.nanmean(df["nvpm_ei_n"])) if "nvpm_ei_n" in df else np.nan,
                             fuel_kg=float(np.nansum(df["fuel_burn"])) if "fuel_burn" in df else np.nan))
    pd.DataFrame(rows).to_parquet(f"{OUT}/{day}.parquet", index=False)
    print(day, "flights", len(flights), "rows", len(rows))


if __name__ == "__main__":
    main(sys.argv[1])
