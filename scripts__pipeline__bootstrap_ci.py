"""Day-block bootstrap 95% CIs for the main metrics (2,000 resamples of days)."""
import glob, numpy as np, pandas as pd
rng = np.random.default_rng(42); NB = 2000
UAE = ["Emirates", "Etihad", "flydubai", "Air Arabia"]
cols = ["date", "airline", "dist_km", "pc_raw_0", "pc_raw_50", "pc_raw_100", "pc_adj_0", "pc_adj_100"]
out = []
for m, name in (("01", "Jan"), ("04", "Apr"), ("07", "Jul"), ("10", "Oct")):
    d = pd.read_parquet(f"points_{m}.parquet", columns=cols); d = d[d.airline.isin(UAE)]
    g = d.assign(**{c: d[c] * d.dist_km for c in cols[3:]}).groupby("date")[["dist_km"] + cols[3:]].sum()
    v = g.values; n = len(g)
    idx = rng.integers(0, n, (NB, n)); s = v[idx].sum(1)          # NB x vars
    share0 = 100 * s[:, 1] / s[:, 0]; ch50 = 100 * (s[:, 2] / s[:, 1] - 1); ch100 = 100 * (s[:, 3] / s[:, 1] - 1)
    adj0 = 100 * s[:, 4] / s[:, 0]; adjch = 100 * (s[:, 5] / s[:, 4] - 1)
    pt = v.sum(0)
    q = lambda a: np.percentile(a, [2.5, 97.5]).round(2)
    out.append(dict(month=name, days=n, share0=round(100 * pt[1] / pt[0], 3), share0_ci=q(share0),
                    ch50=round(100 * (pt[2] / pt[1] - 1), 2), ch50_ci=q(ch50), ch100=round(100 * (pt[3] / pt[1] - 1), 2), ch100_ci=q(ch100),
                    adj_share0=round(100 * pt[4] / pt[0], 3), adj_ch100=round(100 * (pt[5] / pt[4] - 1), 2), adj_ch100_ci=q(adjch)))
print(pd.DataFrame(out).to_string())

# CoCiP energy forcing and targeted allocation
c = pd.concat([pd.read_parquet(f) for f in glob.glob("cocip/*.parquet")]); c = c[c.day.str[5:7].isin(["01", "04", "07", "10"])]
w = c.pivot_table(index=["day", "flight_id"], columns="blend", values=["ef_J", "fuel_kg"], aggfunc="first").dropna()
days = w.index.get_level_values(0).unique().values
byday = {dd: w.xs(dd, level=0) for dd in days}
ch, tg, un = [], [], []
def metrics(frame):
    ef0 = frame[("ef_J", 0)]; tot = ef0.sum()
    r50 = 100 * (frame[("ef_J", 50)].sum() / tot - 1); r100 = 100 * (frame[("ef_J", 100)].sum() / tot - 1)
    gain = ef0 - frame[("ef_J", 50)]; cost = 0.5 * frame[("fuel_kg", 0)]; budget = 0.01 * frame[("fuel_kg", 0)].sum()
    order = (gain / cost).sort_values(ascending=False).index; sel = order[cost.loc[order].cumsum().values <= budget]
    uni = 100 * (ef0.sum() - frame[("ef_J", 1)].sum()) / tot
    return r50, r100, 100 * gain.loc[sel].sum() / tot, uni
pt = metrics(w)
for b in range(500):
    pick = rng.choice(days, len(days)); frame = pd.concat([byday[dd] for dd in pick], keys=range(len(pick)))
    r = metrics(frame); ch.append(r[:2]); tg.append(r[2]); un.append(r[3])
ch = np.array(ch)
print("EF change 50%:", round(pt[0], 2), np.percentile(ch[:, 0], [2.5, 97.5]).round(2), "| 100%:", round(pt[1], 2), np.percentile(ch[:, 1], [2.5, 97.5]).round(2))
print("Targeted 50% (1% budget) EF avoided:", round(pt[2], 1), np.percentile(tg, [2.5, 97.5]).round(1), "| uniform 1%:", round(pt[3], 3), np.percentile(un, [2.5, 97.5]).round(3))
print("ratio targeted/uniform CI:", np.percentile(np.array(tg) / np.array(un), [2.5, 97.5]).round(0))
