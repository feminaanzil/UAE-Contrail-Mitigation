"""Winter 2025 (Jan, Feb, Nov, Dec) summary with day-block bootstrap 95% CIs.

Part 1: persistent-contrail share (SAC + ISSR, % of cruise distance) by month, group and SAF blend; CIs for UAE airlines;
        annual values pool all days (bootstrap resamples days within each month, so every month keeps its weight).
Part 2: CoCiP energy forcing (Emirates + Etihad) by month and for the year, by blend, with CIs;
        targeted vs uniform SAF allocation for the year (1% fuel budget).
Outputs: winter_persistent_by_month_group.csv, winter_persistent_ci.csv, winter_cocip_ci.csv, year_targeting.csv
"""
import glob, os, numpy as np, pandas as pd
os.chdir("./work")
rng = np.random.default_rng(42); NB = 2000
BL = [0, 1, 5, 10, 30, 50, 100]
UAE = ["Emirates", "Etihad", "flydubai", "Air Arabia"]
MONTHS = ["01", "02", "11", "12"]
cols = ["date", "airline", "dist_km", "issr_raw"] + [f"pc_raw_{b}" for b in BL] + ["pc_adj_0", "pc_adj_100", "sac_0", "sac_100"]
q = lambda a: tuple(np.nanpercentile(a, [2.5, 97.5]).round(2))

rows, daily = [], {}
for m in MONTHS:
    d = pd.read_parquet(f"points_{m}.parquet", columns=cols)
    for grp, sub in [("All traffic", d), ("UAE airlines", d[d.airline.isin(UAE)])] + [(a, d[d.airline == a]) for a in UAE]:
        km = sub.dist_km.sum(); r = dict(month=m, group=grp, days=sub.date.nunique(), km=round(km))
        for c in cols[3:]:
            r[c] = 100 * (sub[c] * sub.dist_km).sum() / km
        rows.append(r)
    u = d[d.airline.isin(UAE)]
    daily[m] = u.assign(**{c: u[c] * u.dist_km for c in cols[3:]}).groupby("date")[["dist_km"] + cols[3:]].sum()
tab = pd.DataFrame(rows); tab.to_csv("winter_persistent_by_month_group.csv", index=False)

# CIs for UAE airlines; columns of daily: dist_km, issr_raw, pc_raw_0..100, pc_adj_0, pc_adj_100, sac_0, sac_100
ci_rows, boot = [], {}
for m in MONTHS:
    v = daily[m].values; n = len(v); s = v[rng.integers(0, n, (NB, n))].sum(1); boot[m] = s
for key in MONTHS + ["Winter"]:
    s = sum(boot.values()) if key == "Winter" else boot[key]
    v = sum(daily[m].values.sum(0) for m in MONTHS) if key == "Winter" else daily[key].values.sum(0)
    days = sum(len(daily[m]) for m in MONTHS) if key == "Winter" else len(daily[key])
    share0 = lambda x: 100 * x[..., 2] / x[..., 0]
    ch = lambda x, i: 100 * (x[..., i] / x[..., 2] - 1)
    r = dict(period=key, days=days, share0=round(share0(v), 3), share0_ci=q(share0(s)))
    for b, i in ((1, 3), (10, 5), (50, 7), (100, 8)):
        r[f"ch{b}"] = round(ch(v, i), 2); r[f"ch{b}_ci"] = q(ch(s, i))
    r["adj_share0"] = round(100 * v[9] / v[0], 3); r["adj_ch100"] = round(100 * (v[10] / v[9] - 1), 2)
    r["adj_ch100_ci"] = q(100 * (s[:, 10] / s[:, 9] - 1))
    ci_rows.append(r)
ci = pd.DataFrame(ci_rows); ci.to_csv("winter_persistent_ci.csv", index=False)
pd.set_option("display.width", 250); print(ci.to_string())

# Part 2: CoCiP
c = pd.concat([pd.read_parquet(f) for f in glob.glob("cocip/*.parquet") if f.split("/")[-1][5:7] in MONTHS])
w = c.pivot_table(index=["day", "flight_id"], columns="blend", values=["ef_J", "fuel_kg"], aggfunc="first").dropna()
MON = pd.Series(w.index.get_level_values(0).str[5:7], index=w.index)
full = MON.groupby(MON).apply(lambda x: x.index.get_level_values(0).nunique())
print("CoCiP days per month:", full.to_dict())

def ef_metrics(frame):
    ef0 = frame[("ef_J", 0)]; tot = ef0.sum()
    out = {f"ef_ch{b}": 100 * (frame[("ef_J", b)].sum() / tot - 1) for b in (1, 10, 50, 100)}
    gain = ef0 - frame[("ef_J", 50)]; cost = 0.5 * frame[("fuel_kg", 0)]; budget = 0.01 * frame[("fuel_kg", 0)].sum()
    order = (gain / cost).sort_values(ascending=False).index; sel = order[cost.loc[order].cumsum().values <= budget]
    out["targeted50"] = 100 * gain.loc[sel].sum() / tot; out["targeted_flights_pct"] = 100 * len(sel) / len(frame)
    out["uniform1"] = 100 * (ef0.sum() - frame[("ef_J", 1)].sum()) / tot
    perm = rng.permutation(len(frame)); cs = cost.values[perm].cumsum(); pick_r = perm[cs <= budget]
    out["random50"] = 100 * gain.values[pick_r].sum() / tot
    out["ef0_PJ"] = tot / 1e15; out["flights"] = len(frame)
    return out

res = []
by_day = {dd: g for dd, g in w.groupby(level=0)}
for key in sorted(MON.unique()) + ["Winter"]:
    frame = w if key == "Winter" else w[MON == key]
    fm = MON.loc[frame.index]
    days_by_m = {m: sorted(frame[fm == m].index.get_level_values(0).unique()) for m in sorted(fm.unique())}
    pt = ef_metrics(frame); bs = []
    for _ in range(300 if key == "Winter" else 500):
        pick = [dd for m, ds in days_by_m.items() for dd in rng.choice(ds, len(ds))]   # resample days within months
        bs.append(ef_metrics(pd.concat([by_day[dd] for dd in pick], keys=range(len(pick)))))
    bs = pd.DataFrame(bs)
    r = dict(period=key, days=sum(len(v) for v in days_by_m.values()), **{k: round(v, 3) for k, v in pt.items()})
    for k in ("ef_ch10", "ef_ch50", "ef_ch100", "targeted50", "uniform1", "random50"):
        r[k + "_ci"] = q(bs[k])
    res.append(r)
    print(r, flush=True)
pd.DataFrame(res).to_csv("winter_cocip_ci.csv", index=False)
# profile of the targeted flights (winter, point estimate)
ef0 = w[("ef_J", 0)]; gain = ef0 - w[("ef_J", 50)]; cost = 0.5 * w[("fuel_kg", 0)]; budget = 0.01 * w[("fuel_kg", 0)].sum()
order = (gain / cost).sort_values(ascending=False).index; sel = order[cost.loc[order].cumsum().values <= budget]
meta = c.drop_duplicates(["day", "flight_id"]).set_index(["day", "flight_id"])
prof = meta.loc[sel]
print("targeted flights:", len(sel), "of", len(w), "| by month %:", (100 * pd.Series(sel.get_level_values(0).str[5:7]).value_counts(normalize=True)).round(0).to_dict())
print("by type %:", (100 * prof.type.value_counts(normalize=True)).round(0).head(6).to_dict())
print("airline %:", (100 * prof.callsign.str[:3].value_counts(normalize=True)).round(0).to_dict())
print("share of flights with non-zero EF:", round(100 * (ef0 != 0).mean(), 2), "| EF share Emirates:", round(100 * ef0[meta.loc[w.index].callsign.str[:3].values == "UAE"].sum() / ef0.sum(), 1))
print("positive-EF flights share of total positive EF from top 10%:", round(100 * ef0[ef0 > 0].sort_values(ascending=False).iloc[:max(1, int(0.1 * (ef0 > 0).sum()))].sum() / ef0[ef0 > 0].sum(), 1))


# soot on the winter sample days, lean-burn share of cruise fuel, cruise altitudes
f = pd.read_parquet("fleet_emissions_flights.parquet"); f = f[f.day.str[5:7].isin(MONTHS) & (f.fuel_kg > 0)]
t = f.groupby(["airline", "blend"]).nvpm_n.sum().unstack(); soot = ((t.div(t[0], axis=0) - 1) * 100)[[1, 10, 50, 100]].round(1)
comb = pd.read_csv("fleet_by_airline_type.csv")[["airline", "type", "combustor"]]
f0 = f[f.blend == 0].merge(comb, on=["airline", "type"], how="left")
soot["lean_burn_fuel_pct"] = (100 * f0[f0.combustor.fillna("").str.startswith("lean")].groupby("airline").fuel_kg.sum() / f0.groupby("airline").fuel_kg.sum()).round(0)
soot["sample_days"] = f.day.nunique(); soot["segments"] = f0.groupby("airline").size()
soot.to_csv("winter_soot.csv"); print(soot.to_string())
AIRL = {"UAE": "Emirates", "ETD": "Etihad", "FDB": "flydubai", "ABY": "Air Arabia"}
tr = pd.concat([pd.read_parquet(x, columns=["alt_ft", "callsign", "type"]) for x in sorted(glob.glob("./data/adsb_days/2025.*.parquet")) if x.split("/")[-1][5:7] in MONTHS])
tr = tr[tr.alt_ft >= 25000]; tr["airline"] = tr.callsign.fillna("").str[:3].map(AIRL); tr = tr.dropna(subset=["airline"])
alt = tr.groupby(["airline", "type"]).alt_ft.agg(points="size", median="median", p10=lambda x: x.quantile(.1), p90=lambda x: x.quantile(.9))
alt = alt[alt.points > 5000].round(0); alt.to_csv("winter_cruise_altitudes.csv"); print(alt.to_string())
