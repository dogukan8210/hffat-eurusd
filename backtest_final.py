"""Assignment 2, Task 2. Chronological simulation of two intraday EUR/USD strategies.

Self contained: event detection, execution model, full parameter grids, a day block
bootstrap, a time matched random direction benchmark and a multiple testing adjustment.
Source data are hourly FxPro cTrader OHLC bars.
"""
import json, itertools
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
SRC = HERE / "EURUSD-Hour.csv"          # hourly FxPro cTrader export, supplied alongside
OUT = HERE; PIP = 1e-4; COST = 1.0
SPLIT = pd.Timestamp("2025-11-01"); RNG = np.random.default_rng(11)
R = {}

def load():
    d = pd.read_csv(SRC)
    d["ts"] = pd.to_datetime(d.Date + " " + d.Time, format="%Y.%m.%d %H:%M")
    d = d.set_index("ts").sort_index()
    d["gap_h"] = d.index.to_series().diff().dt.total_seconds().div(3600).fillna(0)
    d["segment"] = (d.gap_h > 1.5).cumsum()
    return d
d = load()
design, hold = d[d.index < SPLIT], d[d.index >= SPLIT]
R["n_bars"] = len(d); R["n_design"] = len(design); R["n_hold"] = len(hold)
R["split"] = str(SPLIT.date()); R["n_segments"] = int(d.segment.nunique())

# ---------------- directional change events ----------------
def dc_events(close, segment, delta):
    p, seg = close.to_numpy(), segment.to_numpy()
    n = len(p); mode = np.zeros(n, int); flags = np.zeros(n, bool); osu = np.zeros(n)
    ext = pdc = p[0]; m = 1
    for i, px in enumerate(p):
        if i == 0 or seg[i] != seg[i-1]:
            ext = pdc = px; m = 1; mode[i] = m; continue
        if m == 1:
            if px > ext: ext = px
            elif px <= ext*(1-delta): m, ext, pdc = -1, px, px; flags[i] = True
        else:
            if px < ext: ext = px
            elif px >= ext*(1+delta): m, ext, pdc = 1, px, px; flags[i] = True
        mode[i] = m; osu[i] = max(m*(px-pdc)/pdc, 0.0)/delta
    return mode, osu, flags

def overshoot_law(data, deltas):
    """Event counts and mean overshoot per threshold, estimated on the given sample."""
    rows = []
    for dl in deltas:
        _, osu, fl = dc_events(data.Close, data.segment, dl)
        idx = np.where(fl)[0]
        peaks = [osu[a:b].max() for a, b in zip(idx[:-1], idx[1:]) if b > a]
        if len(idx) > 5:
            rows.append({"delta_pct": dl*100, "n_events": int(fl.sum()),
                         "mean_os_over_delta": float(np.mean(peaks)) if peaks else np.nan})
    t = pd.DataFrame(rows)
    sl, ic = np.polyfit(np.log(t.delta_pct), np.log(t.n_events), 1)
    r2 = np.corrcoef(np.log(t.delta_pct), np.log(t.n_events))[0,1]**2
    return t, float(sl), float(r2)

DELTAS = [0.0005, 0.001, 0.002, 0.003, 0.004, 0.005]
tab, slope, r2 = overshoot_law(design, DELTAS)
R["count_law"] = {"exponent": round(slope,3), "r2": round(r2,3)}
R["os_ratio"] = {f"{r.delta_pct:.2f}%": round(r.mean_os_over_delta,3) for r in tab.itertuples()}
R["events"] = {f"{r.delta_pct:.2f}%": int(r.n_events) for r in tab.itertuples()}

# ---------------- execution model ----------------
def simulate(data, sigs, label):
    O,H,L,C = (data[c].to_numpy() for c in ("Open","High","Low","Close"))
    gap = data.gap_h.to_numpy(); ts = data.index; out = []
    for s in sigs:
        i = s["entry_idx"]
        if i >= len(data) or gap[i] > 1.5: continue
        side = s["side"]; entry = O[i]
        if s["kind"] == "A":
            target = entry*(1+side*s["delta"]); stop = entry*(1-side*s["delta"])
        else:
            stop = s["stop"]; risk = side*(entry-stop)
            if risk <= 0: continue
            target = entry + side*s["R"]*risk
        px = reason = None; ei = i; last = min(i+s["max_bars"], len(data))
        for j in range(i, last):
            if j > i and gap[j] > 1.5: ei, px, reason = j-1, C[j-1], "session close"; break
            op, hi, lo = O[j], H[j], L[j]
            if side == 1:
                if op <= stop: ei,px,reason = j,op,"stop gap"; break
                if op >= target: ei,px,reason = j,op,"target gap"; break
                if lo <= stop: ei,px,reason = j,stop,"stop"; break
                if hi >= target: ei,px,reason = j,target,"target"; break
            else:
                if op >= stop: ei,px,reason = j,op,"stop gap"; break
                if op <= target: ei,px,reason = j,op,"target gap"; break
                if hi >= stop: ei,px,reason = j,stop,"stop"; break
                if lo <= target: ei,px,reason = j,target,"target"; break
            if "exit_hour" in s and ts[j].hour == s["exit_hour"]:
                ei, px, reason = j, C[j], "scheduled close"; break
        if px is None: ei = max(i, last-1); px, reason = C[ei], "time cap"
        g = side*(px-entry)/PIP
        out.append({"strategy":label,"entry_time":ts[i],"exit_time":ts[ei],"side":side,
                    "gross_pips":g,"net_pips":g-COST,"exit_reason":reason,
                    "holding_hours":(ts[ei]-ts[i]).total_seconds()/3600,
                    "split":"design" if ts[i] < SPLIT else "holdout"})
    tr = pd.DataFrame(out)
    if tr.empty: return tr
    keep = []; busy = pd.Timestamp.min
    for _, r_ in tr.sort_values("entry_time").iterrows():
        if r_.entry_time > busy: keep.append(r_); busy = r_.exit_time
    return pd.DataFrame(keep)

def dur_cap(data, delta, cap=12):
    _, _, fl = dc_events(data.Close, data.segment, delta)
    seg = data.segment.to_numpy(); dur = []
    for s in np.unique(seg):
        idx = np.where((seg == s) & fl)[0]
        dur.extend(b-a for a,b in zip(idx[:-1], idx[1:]))
    return min(cap, max(1, int(np.ceil(np.quantile(dur, 0.95))))) if dur else cap

def strat_A(data, delta, max_bars):
    mode, _, fl = dc_events(data.Close, data.segment, delta)
    return simulate(data, [{"entry_idx":int(i+1),"side":int(mode[i]),"kind":"A",
        "delta":float(delta),"max_bars":max_bars} for i in np.where(fl)[0] if i+1 < len(data)],
        f"A d={delta*100:.2f}%")

def strat_B(data, buf, Rr, rng_end=6, t0=7, t1=15, exit_hour=20, lo_pip=6, hi_pip=60):
    O,H,L,C = (data[c].to_numpy() for c in ("Open","High","Low","Close"))
    hrs = data.index.hour; day = data.index.normalize(); sigs = []
    for _, idx in pd.Series(np.arange(len(data)), index=day).groupby(level=0):
        k = idx.to_numpy()
        pre = k[hrs[k] <= rng_end]; win = k[(hrs[k] >= t0) & (hrs[k] <= t1)]
        if len(pre) < 4 or len(win) == 0: continue
        hi, lo = H[pre].max(), L[pre].min(); w = (hi-lo)/PIP
        if not (lo_pip <= w <= hi_pip): continue
        up, dn = hi + buf*(hi-lo), lo - buf*(hi-lo)
        for j in win:
            if j+1 >= len(data): break
            if C[j] > up: sigs.append({"entry_idx":int(j+1),"side":1,"kind":"B","stop":dn,
                                       "R":Rr,"max_bars":24,"exit_hour":exit_hour}); break
            if C[j] < dn: sigs.append({"entry_idx":int(j+1),"side":-1,"kind":"B","stop":up,
                                       "R":Rr,"max_bars":24,"exit_hour":exit_hour}); break
    return simulate(data, sigs, f"B buf={buf} R={Rr}")

# ---------------- metrics ----------------
def sharpe(tr):
    if tr.empty: return np.nan
    daily = tr.groupby(tr.exit_time.dt.normalize()).net_pips.sum()
    return float(daily.mean()/daily.std(ddof=1)*np.sqrt(252)) if daily.std(ddof=1) else np.nan
def pf(v):
    v = np.asarray(v, float); g = v[v>0].sum(); l = -v[v<=0].sum()
    return float(g/l) if l else np.nan
def mdd(tr):
    e = tr.sort_values("exit_time").net_pips.cumsum().to_numpy()
    return float((e - np.maximum.accumulate(np.r_[0,e])[1:]).min()) if len(e) else np.nan
def block_boot(tr, n=5000):
    """Day block bootstrap of the mean trade, respecting within day dependence."""
    if tr.empty: return (np.nan, np.nan)
    g = [x.net_pips.to_numpy() for _, x in tr.groupby(tr.exit_time.dt.normalize())]
    k = len(g); means = np.empty(n)
    for b in range(n):
        pick = RNG.integers(0, k, k)
        means[b] = np.concatenate([g[i] for i in pick]).mean()
    return (round(float(np.percentile(means,2.5)),2), round(float(np.percentile(means,97.5)),2))
def summarise(tr, tag):
    return {"trades":int(len(tr)), "net_pips":round(float(tr.net_pips.sum()),1),
            "gross_pips":round(float(tr.gross_pips.sum()),1),
            "avg_trade":round(float(tr.net_pips.mean()),2),
            "win_rate":round(float((tr.net_pips>0).mean()*100),1),
            "profit_factor":round(pf(tr.net_pips),3), "sharpe":round(sharpe(tr),2),
            "max_dd":round(mdd(tr),1), "hold_h":round(float(tr.holding_hours.mean()),1),
            "ci95_mean":block_boot(tr)}

# ---------------- parameter search, reported in full ----------------
gridA = []
for dl in DELTAS:
    mb = dur_cap(design, dl)
    t = strat_A(d, dl, mb); td = t[t.split=="design"]
    if len(td) >= 100: gridA.append({"delta_pct":round(dl*100,2),"max_bars":mb,
        "design_trades":len(td),"design_sharpe":round(sharpe(td),2),
        "design_avg":round(float(td.net_pips.mean()),2)})
gridB = []
for buf, Rr in itertools.product([0.0,0.10,0.25],[1.0,1.5,2.0]):
    t = strat_B(d, buf, Rr); td = t[t.split=="design"]
    if len(td) >= 100: gridB.append({"buffer":buf,"R":Rr,"design_trades":len(td),
        "design_sharpe":round(sharpe(td),2),"design_avg":round(float(td.net_pips.mean()),2)})
R["gridA"], R["gridB"] = gridA, gridB
bestA = max(gridA, key=lambda x: x["design_sharpe"]); bestB = max(gridB, key=lambda x: x["design_sharpe"])
R["selected"] = {"A":bestA, "B":bestB}

# how each grid specification behaves out of sample: the selection diagnostic
for g_ in gridA:
    t = strat_A(d, g_["delta_pct"]/100, g_["max_bars"]); th = t[t.split=="holdout"]
    g_["hold_trades"] = len(th)
    g_["hold_sharpe"] = round(sharpe(th),2) if len(th) else None
    g_["hold_avg"] = round(float(th.net_pips.mean()),2) if len(th) else None
for g_ in gridB:
    t = strat_B(d, g_["buffer"], g_["R"]); th = t[t.split=="holdout"]
    g_["hold_trades"] = len(th)
    g_["hold_sharpe"] = round(sharpe(th),2) if len(th) else None
    g_["hold_avg"] = round(float(th.net_pips.mean()),2) if len(th) else None
R["pos_design"] = {"A":sum(x["design_avg"]>0 for x in gridA), "B":sum(x["design_avg"]>0 for x in gridB)}
R["pos_hold"] = {"A":sum((x["hold_avg"] or 0)>0 for x in gridA), "B":sum((x["hold_avg"] or 0)>0 for x in gridB)}
R["n_specs"] = {"A":len(gridA), "B":len(gridB)}

trA = strat_A(d, bestA["delta_pct"]/100, bestA["max_bars"])
trB = strat_B(d, bestB["buffer"], bestB["R"])
for nm, tr in (("A",trA),("B",trB)):
    R[nm] = {"design":summarise(tr[tr.split=="design"],nm), "holdout":summarise(tr[tr.split=="holdout"],nm)}
    R[nm]["exit_mix"] = tr.exit_reason.value_counts(normalize=True).round(3).to_dict()

# ---------------- time matched random direction benchmark ----------------
def benchmark(tr, data, kind, n=2000):
    """Same entry bars and same exit rules, random side."""
    tot = []
    idx = {t:i for i,t in enumerate(data.index)}
    base = [{"entry_idx":idx[t], "kind":kind} for t in tr.entry_time]
    for b in range(n):
        sigs = []
        for k, s in enumerate(base):
            side = int(RNG.choice([-1,1]))
            if kind == "A": sigs.append({**s,"side":side,"delta":bestA["delta_pct"]/100,"max_bars":bestA["max_bars"]})
            else:
                i = s["entry_idx"]; O = data.Open.to_numpy()[i]
                sigs.append({**s,"side":side,"stop":O*(1-side*0.0015),"R":bestB["R"],"max_bars":24,"exit_hour":20})
        t = simulate(data, sigs, "bench")
        if len(t): tot.append(t.net_pips.mean())
    return round(float(np.mean(tot)),2), (round(float(np.percentile(tot,2.5)),2), round(float(np.percentile(tot,97.5)),2))
hA = trA[trA.split=="holdout"]; hB = trB[trB.split=="holdout"]
R["bench_A"] = benchmark(hA, hold, "A", 400); R["bench_B"] = benchmark(hB, hold, "B", 400)

# ---------------- cost sensitivity ----------------
def costs(tr):
    return {str(c): round(float((tr.gross_pips - c).sum()),1) for c in (0,0.5,1.0,1.5,2.0)}
R["cost_A_full"] = costs(trA); R["cost_B_full"] = costs(trB)
R["cost_A_hold"] = costs(hA); R["cost_B_hold"] = costs(hB)


# ---------------- deflated Sharpe ratio, Bailey and Lopez de Prado (2014) ----------------
GAMMA = 0.5772156649015329
def deflated_sharpe(tr, n_trials):
    """Probability the design Sharpe survives the search over n_trials specifications."""
    x = tr.groupby(tr.exit_time.dt.normalize()).net_pips.sum().to_numpy(float)
    T = len(x)
    if T < 3 or x.std(ddof=1) == 0: return None
    sr = x.mean()/x.std(ddof=1)
    g3, g4 = float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))
    e = (1-GAMMA)*stats.norm.ppf(1-1/n_trials) + GAMMA*stats.norm.ppf(1-1/(n_trials*np.e))
    sig = np.sqrt((1 - g3*sr + (g4-1)/4*sr**2)/(T-1))
    sr0 = sig*e
    return {"days": T, "sharpe_ann": round(sr*np.sqrt(252),2), "expected_max_ann": round(sr0*np.sqrt(252),2),
            "trials": n_trials, "dsr": round(float(stats.norm.cdf((sr-sr0)/sig)),3)}
R["deflated"] = {nm: {sp: deflated_sharpe(tr[tr.split==sp], len(g))
                      for sp in ("design","holdout")}
                 for nm, tr, g in (("A",trA,gridA), ("B",trB,gridB))}

trA.to_csv(OUT/"trades_A.csv", index=False); trB.to_csv(OUT/"trades_B.csv", index=False)
json.dump(R, open(OUT/"results.json","w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
