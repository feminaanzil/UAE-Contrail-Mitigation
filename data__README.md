# Input data

Large inputs are not stored in this repository (GitHub's file limit is 100 MB). They are either downloaded from the
original open sources or archived separately (see "Archived copies" below).

## 1. ADS-B trajectories (adsb.lol)

- Source: <https://github.com/adsblol/globe_history_2025> (daily release archives), Open Database Licence.
- Days: 113 winter days of 2025 — January (26 days), February (28), November (30), December (29).
  No archive exists for 1, 11, 18, 19 and 21 January and 25 and 31 December; the 27 December archive is incomplete.
- Filter (`scripts/data/filter_adsb_day.py`): 10–40°N, 30–70°E, barometric altitude ≥ 20,000 ft, at most one point
  per aircraft per 60 s. One parquet file per day, packed as `UAE_flight_tracks_2025_winter.zip` for the notebook.
- Airlines by callsign prefix: UAE (Emirates), ETD (Etihad), FDB (flydubai), ABY (Air Arabia).

## 2. ERA5 for contrail conditions (Copernicus Climate Data Store)

- Dataset: *ERA5 hourly data on pressure levels* (reanalysis-era5-pressure-levels), GRIB format.
- Variables: temperature, relative humidity.
- Levels: 150, 175, 200, 225, 250, 300, 350, 400 hPa. Area: 40°N, 30°E, 10°N, 70°E. All 24 hours.
- Days: the 113 study days plus the following day of each.
- A CDS account and API key are needed. Keep the key in `~/.cdsapirc` and never commit it to the repository.

## 3. ERA5 for CoCiP (ARCO-ERA5, no account needed)

- `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`, read anonymously by the notebook
  (sections 14a, 15a, 15e) and by `scripts/data/download_era5_arco.py`.
- Pressure-level fields: temperature, specific humidity, u, v, vertical velocity, specific cloud ice water content.
- Single-level fields: top-of-atmosphere net solar and thermal radiation.

## Archived copies

The filtered track archive and the per-day CoCiP outputs (`results/cocip/`, `results/cocip_alt/`, `results/cocip_hum/`)
and `results/state_after_14b.pkl` are archived on Zenodo: DOI to be added.
