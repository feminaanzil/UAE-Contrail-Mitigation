# Contrail mitigation for UAE airlines: SAF allocation vs forecast-based altitude adjustment

Code and summary results for the paper

> Anzil, F. (2026). *Contrail mitigation for UAE airlines: comparing sustainable aviation fuel allocation and
> forecast-based altitude adjustment.* Emirates Aviation University, Dubai, United Arab Emirates. (Manuscript in preparation.)

The study uses only open data — adsb.lol ADS-B trajectories and ERA5 reanalysis — for 113 winter days of 2025
(January, February, November and December) over 10–40°N, 30–70°E. It quantifies:

- how often UAE-airline cruise meets persistent-contrail conditions, and how SAF blends of 1–100% change that;
- the soot reduction from SAF by airline and combustor type (conventional vs lean-burn);
- CoCiP contrail energy forcing for 65,116 Emirates and Etihad flights, with SAF blends of 0, 1, 10, 50 and 100%;
- how much forcing the UAE's 1% SAF volume avoids when allocated uniformly, from a 6-hour forecast, or with perfect knowledge;
- forecast-based altitude adjustment (±1,000/±2,000 ft), its fuel penalty, lead-time, humidity and air-traffic sensitivity;
- climate value, cost per tonne CO₂-equivalent and CORSIA credit value of both measures;
- a LightGBM forecast of persistent-contrail conditions 6 hours ahead, validated against physics persistence.

## Repository contents

All files are in the top folder; the part of a name before `__` shows its group.

| File | What it is |
| --- | --- |
| `SAF_contrail_UAE_Winter2025.ipynb` | Complete Colab notebook: Parts A (sections 1–14), B (15a–15e), C (15f) |
| `scripts__data__filter_adsb_day.py` | Filters one adsb.lol daily archive to the study box (≥ 20,000 ft, one point per minute) |
| `scripts__data__download_era5_arco.py` | Downloads daily ERA5 fields for CoCiP from ARCO-ERA5 (edit `DAYS` for the winter days) |
| `scripts__pipeline__match_and_sac.py` | Reference pipeline: ERA5 matching, SAC and ice supersaturation per SAF blend |
| `scripts__pipeline__fleet_emissions.py` | Reference pipeline: Poll–Schumann fuel burn and soot per flight and blend |
| `scripts__pipeline__altitudes_and_threshold.py` | Flown cruise altitudes and SAC threshold temperature by flight level |
| `scripts__pipeline__rh_interp_sens.py` | Humidity-interpolation sensitivity |
| `scripts__pipeline__bootstrap_ci.py`, `scripts__pipeline__winter_summary.py` | Day-block bootstrap intervals and winter tables |
| `scripts__pipeline__cocip_run.py` | CoCiP for one day (cross-check only; the paper's CoCiP numbers come from notebook section 14a) |
| `results__main_pipeline__*.csv` | Winter summary tables from the reference pipeline (persistent shares, soot, altitudes, SAC threshold) |
| `results__colab__README.md` | List of the notebook's output tables and figures (to be added) |
| `data__README.md` | Where to get the input data and how it was filtered |

The reference scripts use relative paths: put inputs in `./data` and outputs go to `./work`.

## How to reproduce

1. **Inputs** (see `data__README.md`): ERA5 GRIB files (temperature and relative humidity, 150–400 hPa, hourly) for the
   113 days plus the following day, and the filtered track archive `UAE_flight_tracks_2025_winter.zip`.
2. Put both in one Google Drive folder and open `SAF_contrail_UAE_Winter2025.ipynb` in Google Colab.
3. Runtime → Change runtime type → **CPU**. Edit the two paths in section 2 and run the cells in order.
4. Long steps (14a, 15a, 15e) save each day to Drive and skip finished days, so a disconnect loses at most one day.
   After a disconnect in Part B or C, run the *B0* or *C0* restore cells instead of repeating Part A.

Approximate run times on a Colab CPU runtime: Part A ≈ 10 h (most of it CoCiP in 14a), Part B ≈ 4 h, Part C ≈ 15 min.
CoCiP's extra ERA5 fields (winds, vertical velocity, cloud ice, radiation) are read anonymously from the public
ARCO-ERA5 copy on Google Cloud; no account is needed for them.

## Where each result in the paper comes from

| Paper | Notebook section | Output file (notebook outputs: to be added at the journal stage) |
| --- | --- | --- |
| 4.1 Flown cruise altitudes | 7; reference pipeline | `results__main_pipeline__winter_cruise_altitudes.csv` |
| 4.2, Table 3 Persistent-contrail conditions | 6; reference pipeline | `results__main_pipeline__winter_persistent_ci.csv`, `results__main_pipeline__winter_persistent_by_month_group.csv` |
| 4.3 SAC threshold shift | reference pipeline | `results__main_pipeline__sac_threshold_by_FL.csv` |
| 4.4, Table 4 Soot by airline | reference pipeline | `results__main_pipeline__winter_soot.csv` |
| 4.5, Table 5, Figure 1 Contrail forcing by blend and month | 14b | `14_forcing_by_blend.csv` |
| 4.6 Day/night and concentration | 14b | `14_day_night.csv`, `14_tradeoff_and_concentration.png` |
| 4.7, Table 6 SAF allocation | 14b | `14_allocation_strategies.csv` |
| 4.8, Table 7, Figure 2 Altitude adjustment | 15b, 15c | `15_altitude_vs_saf.csv`, `15c_warming_only_and_fuel.csv` |
| 4.8, Table 8 Air-traffic constraints | 15f (C1) | `15f_levels_and_capacity.csv` |
| 4.5 February influence | 15f (C2) | `15f_february_influence.csv` |
| 4.9, Figure 3 Lead time and month | 15d | `15d_lead_time.csv`, `15d_altitude_by_month.csv` |
| 4.10, Table 9 Humidity sensitivity | 15e | `15e_humidity_sensitivity.csv` |
| 4.11, Table 10 Cost and CORSIA | 14b | `14_co2_corsia_economics.csv`, `14_corsia_credit_value.csv` |
| 4.12, Table 11 Machine learning | 10, 12, 13 | printed in the notebook; `ml_sample_v2.parquet` on Drive |

## Software

Python 3 on Google Colab with pycontrails, xarray, cfgrib/eccodes, zarr/gcsfs, LightGBM, SHAP, pandas, NumPy, SciPy,
matplotlib and seaborn. Exact versions are listed in `requirements.txt`.

## Data licences and citation

- ADS-B trajectories: [adsb.lol globe history](https://github.com/adsblol/globe_history_2025), Open Database Licence (ODbL).
  Derived track files shared from this project are under the same licence.
- ERA5: Hersbach et al. (2020), Copernicus Climate Change Service; ARCO-ERA5 on Google Cloud.
- Engine emissions: ICAO Aircraft Engine Emissions Databank, via pycontrails.
- Code in this repository: MIT licence (see `LICENSE`). If you use it, please cite the paper and this repository
  (see `CITATION.cff`).
