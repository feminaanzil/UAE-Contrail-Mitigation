"""Download study days from Google's ARCO-ERA5 into one netCDF per day (low memory).

pl_dYYYYMMDD.nc : t,q,u,v,w,ciwc on 150-400 hPa, 24 hourly steps (CDS-style names/dims)
sl_dYYYYMMDD.nc : tsr, ttr, tisr (accumulated J m-2), 24 hourly steps
Order: full months Jan, Apr, Jul, Oct 2025, then 4 sample days in the other months.
"""
import calendar, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, xarray as xr

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LEVELS = [150, 175, 200, 225, 250, 300, 350, 400]
PL = {"temperature": "t", "specific_humidity": "q", "u_component_of_wind": "u", "v_component_of_wind": "v",
      "vertical_velocity": "w", "specific_cloud_ice_water_content": "ciwc"}
SL = {"top_net_solar_radiation": "tsr", "top_net_thermal_radiation": "ttr", "toa_incident_solar_radiation": "tisr"}
OUT = "./data/era5_2025/daily"
os.makedirs(OUT, exist_ok=True)

DAYS = []
for m in (1, 4, 7, 10):
    DAYS += [f"2025-{m:02d}-{d:02d}" for d in range(1, calendar.monthrange(2025, m)[1] + 1)]
DAYS.append("2025-11-01")                      # next-day 00 UTC for 31 Oct
for m in (2, 3, 5, 6, 8, 9, 11, 12):
    days = ["12", "15", "22", "29"] if m == 6 else ["01", "08", "15", "22"]
    DAYS += [f"2025-{m:02d}-{d}" for d in days]

ds = xr.open_zarr(URL, chunks=None, storage_options=dict(token="anon"))
box = dict(latitude=slice(40, 10), longitude=slice(30, 70))
lat = ds.latitude.sel(latitude=box["latitude"]).values
lon = ds.longitude.sel(longitude=box["longitude"]).values


def fetch(var, t, levels):
    for attempt in range(5):
        try:
            sel = ds[var].sel(time=t, **box)
            if levels:
                sel = sel.sel(level=LEVELS)
            return sel.values.astype("float32")
        except Exception as e:
            err = e; time.sleep(3 * (attempt + 1))
    raise err


def write(path, data, times, levels):
    coords = {"valid_time": pd.DatetimeIndex(times), "latitude": lat, "longitude": lon}
    if levels:
        coords["pressure_level"] = np.array(LEVELS, float)
    enc = {k: {"zlib": True, "complevel": 1} for k in data}
    xr.Dataset(data, coords=coords).to_netcdf(path + ".part", encoding=enc)
    os.replace(path + ".part", path)


def do_day(day):
    tag = day.replace("-", "")
    times = [pd.Timestamp(f"{day} {h:02d}:00") for h in range(24)]
    for kind, vars_, levels in (("pl", PL, True), ("sl", SL, False)):
        path = f"{OUT}/{kind}_d{tag}.nc"
        if os.path.exists(path):
            continue
        dims = ("valid_time", "pressure_level", "latitude", "longitude") if levels else ("valid_time", "latitude", "longitude")
        data = {}
        with ThreadPoolExecutor(5) as ex:
            for var, short in vars_.items():
                data[short] = (dims, np.stack(list(ex.map(lambda t: fetch(var, t, levels), times))))
        write(path, data, times, levels)
    print(time.strftime("%H:%M:%S"), "day", day, flush=True)


if __name__ == "__main__":
    for d in DAYS:
        do_day(d)
    print("ALL DONE", flush=True)
