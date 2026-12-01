"""Assignment 1, Question 2: consolidated diagnostics for EUR/USD hourly bars.

Source: FxPro cTrader hourly OHLC export, 3 May 2024 to 28 July 2026.
Market closures are separated from ordinary hourly observations throughout.
All figures quoted in the written answer are produced here.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats, optimize
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf

HERE = Path(__file__).resolve().parent
SRC = HERE / "EURUSD-Hour.csv"          # hourly FxPro cTrader export, supplied alongside
OUT = HERE
R = {}

df = pd.read_csv(SRC)
df["ts"] = pd.to_datetime(df.Date + " " + df.Time, format="%Y.%m.%d %H:%M")
df = df.set_index("ts").sort_index()
p = np.log(df.Close.to_numpy()); H = np.log(df.High.to_numpy()); L = np.log(df.Low.to_numpy())
idx = df.index
gap = idx.to_series().diff().dt.total_seconds().to_numpy()/3600
regular = gap <= 1.5                      # element t is a genuine one-hour return
r_all = np.diff(p); reg = regular[1:]
r = r_all[reg]; rgap = r_all[~reg]
seg = np.concatenate([[0], np.cumsum(~reg)])   # contiguous trading segments

R["n_bars"] = int(len(df)); R["n_hourly"] = int(len(r)); R["n_gap"] = int(len(rgap))
R["start"] = str(idx[0].date()); R["end"] = str(idx[-1].date())
R["dup_ts"] = int(idx.duplicated().sum()); R["zero_range"] = int((df.High == df.Low).sum())
R["unchanged_close_pct"] = round(100*float((r == 0).mean()), 2)
R["max_gap_bp"] = round(float(np.abs(rgap).max())*1e4, 1)

# ---- server clock identified from the weekly closure pattern -----------------
last = idx[np.where(~reg)[0]]; first = idx[np.where(~reg)[0] + 1]
R["close_hours"] = pd.Series([(t.day_name()[:3], int(t.hour)) for t in last]).value_counts().head(4).to_dict().__str__()
R["open_hours"] = pd.Series([(t.day_name()[:3], int(t.hour)) for t in first]).value_counts().head(4).to_dict().__str__()

# ---- volatility signature over identical 24 hour windows ---------------------
blocks = []
for s_ in pd.Series(p).groupby(seg):
    a = s_[1].to_numpy()
    for i in range(0, len(a)-24, 24):
        blocks.append(a[i:i+25])
blocks = np.array(blocks); R["n_blocks"] = int(len(blocks))
def sig(h, bl):
    return float(np.sqrt(np.mean([(np.diff(a[::h])**2).sum() for a in bl])*252)*100)
HS = (1, 2, 3, 4, 6, 8, 12)
R["signature"] = {f"{h}h": round(sig(h, blocks), 2) for h in HS}
rng = np.random.default_rng(7)
bs = {h: [sig(h, blocks[rng.integers(0, len(blocks), len(blocks))]) for _ in range(400)] for h in HS}
R["signature_se"] = {f"{h}h": round(float(np.std(bs[h])), 2) for h in HS}

# ---- non-overlapping horizon returns within segments -------------------------
def horizon(h):
    ch = []
    for s in pd.Series(p).groupby(seg):
        a = s[1].to_numpy()
        if len(a) > h: ch.append(a[h::h] - a[:-h:h])
    return np.concatenate(ch) if ch else np.array([])
R["rms_ann"] = {f"{h}h": round(float(np.sqrt((horizon(h)**2).mean()*(252*24/h))*100), 2) for h in (1,2,4,8,24)}

# ---- effective spread from data already in the file --------------------------
cov1 = float(np.cov(r[1:], r[:-1])[0,1])
R["ac1"] = round(float(np.corrcoef(r[1:], r[:-1])[0,1]), 3)
R["roll_bp"] = round(2*np.sqrt(-cov1)*1e4, 2) if cov1 < 0 else None
k = 3 - 2*np.sqrt(2); b = []; g = []
for t in range(1, len(H)):
    if not regular[t]: continue
    b.append((H[t]-L[t])**2 + (H[t-1]-L[t-1])**2)
    g.append((max(H[t],H[t-1]) - min(L[t],L[t-1]))**2)
b = np.array(b); g = np.array(g)
al = (np.sqrt(2*b) - np.sqrt(b))/k - np.sqrt(g/k)
S = np.clip(2*(np.exp(al)-1)/(1+np.exp(al)), 0, None)
R["cs_median_bp"] = round(float(np.median(S))*1e4, 2); R["cs_mean_bp"] = round(float(S.mean())*1e4, 2)

# implied noise bias at hourly frequency, additive noise model
sig2_h = float((r**2).mean()); R["hourly_rms_bp"] = round(np.sqrt(sig2_h)*1e4, 2)
for nm, sp in (("roll", R["roll_bp"]), ("cs", R["cs_median_bp"])):
    omega = (sp/2)/1e4
    R[f"bias_{nm}_pct"] = round(100*2*omega**2/sig2_h, 2)
    R[f"bias10_minutes_{nm}"] = round(60*(2*omega**2/0.10)/sig2_h, 1)  # horizon where bias hits 10%
# range based cross check
R["park_cc_ratio"] = round(sig2_h/float((((H-L)[1:][reg])**2/(4*np.log(2))).mean()), 3)

# ---- random walk tests -------------------------------------------------------
def vr(x, q):
    x = np.asarray(x); n = len(x); mu = x.mean()
    v1 = ((x-mu)**2).sum()/(n-1)
    qs = np.convolve(x, np.ones(q), "valid")
    vq = ((qs - q*mu)**2).sum()/(q*(n-q+1)*(1-q/n))
    th = 0.0; den = ((x-mu)**2).sum()**2
    for j in range(1, q):
        th += (2*(q-j)/q)**2 * ((((x[j:]-mu)**2)*((x[:-j]-mu)**2)).sum()/den)
    return float(vq/v1), float((vq/v1 - 1)/np.sqrt(th))
qs = (2, 4, 8, 24)
R["vr"] = {f"q{q}": [round(v, 3), round(z, 2)] for q, (v, z) in ((q, vr(r, q)) for q in qs)}
zmax = max(abs(vr(r, q)[1]) for q in qs)
R["chow_denning"] = [round(zmax, 2), round(float(1-(2*stats.norm.cdf(zmax)-1)**len(qs)), 3)]

R["lb10_r"] = round(float(acorr_ljungbox(r, lags=[10]).lb_pvalue.iloc[0]), 3)
R["lb10_absr"] = float(acorr_ljungbox(np.abs(r), lags=[10]).lb_pvalue.iloc[0])
R["arch12"] = round(float(het_arch(r, nlags=12)[0]), 1)
a = acf(np.abs(r), nlags=200, fft=True)
R["acf_abs"] = {f"lag{l}": round(float(a[l]), 3) for l in (1, 24, 120, 200)}

# ---- long memory: bandwidth sensitivity and local Whittle --------------------
def gph(x, m):
    x = np.asarray(x) - np.mean(x); n = len(x)
    I = np.abs(np.fft.rfft(x))**2/(2*np.pi*n)
    lam = 2*np.pi*np.arange(1, m+1)/n
    X = np.log(4*np.sin(lam/2)**2); Y = np.log(I[1:m+1])
    d = -np.polyfit(X, Y, 1)[0]
    return float(d), float(np.pi/np.sqrt(24*m))
def whittle(x, m):
    x = np.asarray(x) - np.mean(x); n = len(x)
    I = np.abs(np.fft.rfft(x))**2/(2*np.pi*n)
    lam = 2*np.pi*np.arange(1, m+1)/n; Ij = I[1:m+1]
    f = lambda d: np.log(np.mean(lam**(2*d)*Ij)) - 2*d*np.mean(np.log(lam))
    return float(optimize.minimize_scalar(f, bounds=(-0.49, 0.99), method="bounded").x)
absr = np.abs(r); n = len(r)
R["gph"] = {f"n^{e}": [round(gph(absr, int(n**e))[0], 3), round(gph(absr, int(n**e))[1], 3)] for e in (0.4, 0.5, 0.6)}
R["whittle"] = {f"n^{e}": round(whittle(absr, int(n**e)), 3) for e in (0.4, 0.5, 0.6)}
R["gph_returns"] = round(gph(r, int(n**0.5))[0], 3)
hourly = pd.Series(absr, index=idx[1:][reg])
prof = hourly.groupby(hourly.index.hour).mean()
adj = (hourly/hourly.index.hour.map(prof).to_numpy()).to_numpy()
R["gph_deseason"] = round(gph(adj, int(n**0.5))[0], 3)
half = n//2
R["gph_halves"] = [round(gph(absr[:half], int(half**0.5))[0], 3), round(gph(absr[half:], int(half**0.5))[0], 3)]

# ---- tails -------------------------------------------------------------------
def hill(x, k):
    s = np.sort(np.abs(x))[::-1]
    return float(1/(np.log(s[:k]).mean() - np.log(s[k])))
R["hill"] = {str(kk): round(hill(r, kk), 2) for kk in (50, 100, 200, 400, 800, 1500)}
R["hill_left"] = round(hill(r[r < 0], 200), 2); R["hill_right"] = round(hill(r[r > 0], 200), 2)
R["kurt"] = round(float(stats.kurtosis(r, fisher=False)), 2)
R["kurt_deseason"] = round(float(stats.kurtosis(adj*np.sign(r), fisher=False)), 2)
R["t_df"] = round(float(stats.t.fit(r/np.std(r))[0]), 2)
R["kurt_h"] = {f"{h}h": round(float(stats.kurtosis(horizon(h), fisher=False)), 2) for h in (1,2,4,8,24)}

# ---- seasonality and scaling -------------------------------------------------
R["hour_peak"] = [int(prof.idxmax()), round(float(prof.max())*1e4, 2)]
R["hour_trough"] = [int(prof.idxmin()), round(float(prof.min())*1e4, 2)]
R["hour_ratio"] = round(float(prof.max()/prof.min()), 2)
hs = np.array([1,2,3,4,6,8,12,24,48,72]); ma = np.array([np.abs(horizon(h)).mean() for h in hs])
sl, ic = np.polyfit(np.log(hs), np.log(ma), 1)
R["scaling"] = [round(float(np.exp(ic))*1e4, 2), round(float(sl), 3)]
R["scaling_r2"] = round(float(np.corrcoef(np.log(hs), np.log(ma))[0,1]**2), 4)


# ---- noise robust estimators actually applied to the 24 hour windows --------
ANN = lambda v: float(np.sqrt(np.mean(v)*252)*100)
RV = np.array([(np.diff(a)**2).sum() for a in blocks])
RK = np.array([(lambda x: (x**2).sum() + 2*(x[1:]*x[:-1]).sum())(np.diff(a)) for a in blocks])
def tsrv(a, K, adjust=True):                      # Zhang, Mykland & Ait-Sahalia (2005)
    x = np.diff(a); n = len(x)
    sub = np.mean([(np.diff(a[k::K])**2).sum() for k in range(K)])
    nbar = (n - K + 1)/K
    v = sub - (nbar/n)*(x**2).sum()
    return v/(1 - nbar/n) if adjust else v
omega = (R["roll_bp"]/2)/1e4                      # noise sd implied by the Roll spread
RVc = RV - 2*24*omega**2
def _se(v, B=500):
    g = np.random.default_rng(11)
    return float(np.std([ANN(v[g.integers(0, len(v), len(v))]) for _ in range(B)]))
R["rv_plain"]  = [round(ANN(RV), 2),  round(_se(RV), 2)]
R["rv_kernel"] = [round(ANN(RK), 2),  round(_se(RK), 2)]     # one lag realised kernel
R["rv_roll"]   = [round(ANN(RVc), 2), round(_se(RVc), 2)]    # Roll implied bias correction
R["tsrv_by_K"] = {f"K={K}": round(ANN(np.array([tsrv(a, K) for a in blocks])), 2) for K in (2, 3, 4, 6, 8)}

# ---- Hill standard errors: which moments exist ------------------------------
R["hill_ci"] = {}
for kk in (50, 100, 200, 400, 800, 1500):
    al = hill(r, kk); s_ = al/np.sqrt(kk)
    R["hill_ci"][str(kk)] = [round(al-1.96*s_, 2), round(al+1.96*s_, 2)]
R["hill_var_exists"] = all(v[0] > 2 for v in R["hill_ci"].values())
R["hill_kurt_absent_from"] = min(int(k) for k, v in R["hill_ci"].items() if v[1] < 4)

# ---- value at risk: Gaussian versus empirical, and scaling in time ----------
sd = float(r.std())
R["var_gauss_gap"] = {}
for q in (0.99, 0.999):
    e = -float(np.quantile(r, 1-q)); g = -float(stats.norm.ppf(1-q))*sd
    R["var_gauss_gap"][f"{q}"] = [round(e*1e4, 2), round(g*1e4, 2), round(e/g, 2)]
q1 = -float(np.quantile(r, 0.01)); g2 = np.random.default_rng(13)
R["var_sqrt_time"] = {}
for h in (2, 4, 8, 12, 24):
    x = horizon(h); qh = -float(np.quantile(x, 0.01))
    bs = [-np.quantile(x[g2.integers(0, len(x), len(x))], 0.01) for _ in range(500)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    R["var_sqrt_time"][f"{h}h"] = [round(qh*1e4, 2), round(lo*1e4, 2), round(hi*1e4, 2),
                                   round(q1*np.sqrt(h)*1e4, 2), round(qh/(q1*np.sqrt(h)), 2)]

# ---- Figure 1 ---------------------------------------------------------------
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "figure.dpi": 200})
BLUE, RED = "#2a6ebb", "#c0392b"
fig, ax = plt.subplots(2, 2, figsize=(6.3, 4.2))
hs_ = np.array(HS); sv = np.array([R["signature"][f"{h}h"] for h in HS])
se_ = np.array([R["signature_se"][f"{h}h"] for h in HS])
ax[0,0].errorbar(hs_, sv, yerr=se_, marker="o", ms=3, lw=1, color=BLUE, capsize=2)
ax[0,0].plot(hs_, np.sqrt(np.maximum(sv[0]**2 - (252*100**2)*2*omega**2*(24/hs_ - 24/hs_[0]), 0)),
             ls="--", lw=1, color=RED, label="implied by Roll spread")
ax[0,0].set_title("(a) Volatility signature, identical 24h windows")
ax[0,0].set_xlabel("sampling interval (hours)"); ax[0,0].set_ylabel("annualised volatility (%)")
ax[0,0].legend(frameon=False, fontsize=6)
ac = acf(np.abs(r), nlags=200, fft=True)
ax[0,1].bar(np.arange(1, 201), ac[1:201], width=1.0, color=BLUE)
for L in (24, 120): ax[0,1].axvline(L, color=RED, ls=":", lw=0.8)
ax[0,1].set_title("(b) ACF of absolute returns"); ax[0,1].set_xlabel("lag (hours)")
ax[0,1].set_ylabel("autocorrelation")
ax[1,0].bar(prof.index, prof.to_numpy()*1e4, color=BLUE)
ax[1,0].axvspan(12.5, 16.5, color=RED, alpha=0.12)
ax[1,0].text(14.5, prof.max()*1e4*1.02, "London / New York overlap", ha="center", fontsize=5.5, color=RED)
ax[1,0].set_title("(c) Intraday volatility profile")
ax[1,0].set_xlabel("hour of day (server clock, UTC)"); ax[1,0].set_ylabel("mean |r| (basis points)")
z = np.sort(np.abs(r)/r.std())[::-1]; sf = np.arange(1, len(z)+1)/len(z)
ax[1,1].loglog(z, sf, color=BLUE, lw=1, label="EUR/USD hourly")
gz = np.linspace(max(z[z > 0].min(), 1e-3), z.max(), 300)
ax[1,1].loglog(gz, 2*(1-stats.norm.cdf(gz)), color="0.45", lw=1, ls="--", label="Gaussian")
al200 = hill(r, 200)
ax[1,1].loglog(gz, sf[199]*(gz/z[199])**(-al200), color=RED, lw=0.9, ls=":",
               label=f"power law, a={al200:.2f}")
ax[1,1].set_ylim(1e-4, 1.5); ax[1,1].set_title("(d) Tail of the return distribution")
ax[1,1].set_xlabel("standardised |return|"); ax[1,1].set_ylabel("survival probability")
ax[1,1].legend(frameon=False, fontsize=5.5)
fig.tight_layout(); fig.savefig(OUT/"figure1.png"); plt.close(fig)

# ---- Figure 2 ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.0))
ks = np.arange(30, 2001, 10); hv = np.array([hill(r, int(k)) for k in ks])
ax[0].plot(ks, hv, color=BLUE, lw=1); ax[0].axhline(2, color=RED, ls=":", lw=0.8)
ax[0].set_title("(a) Hill tail index"); ax[0].set_xlabel("order statistics k"); ax[0].set_ylabel("alpha")
kh = np.array([1, 2, 4, 8, 24]); kv = np.array([R["kurt_h"][f"{h}h"] for h in kh])
ax[1].plot(kh, kv, marker="o", ms=3, lw=1, color=BLUE); ax[1].axhline(3, color=RED, ls=":", lw=0.8)
ax[1].set_xscale("log"); ax[1].set_title("(b) Kurtosis by horizon")
ax[1].set_xlabel("horizon (hours)"); ax[1].set_ylabel("kurtosis")
ax[2].loglog(hs, ma*1e4, "o", ms=3, color=BLUE)
ax[2].loglog(hs, np.exp(ic)*hs**sl*1e4, color=RED, lw=1, label=f"{np.exp(ic)*1e4:.2f} h^{sl:.3f}")
ax[2].set_title("(c) Mean absolute return scaling")
ax[2].set_xlabel("horizon (hours)"); ax[2].set_ylabel("mean |r| (basis points)")
ax[2].legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(OUT/"figure2.png"); plt.close(fig)

json.dump(R, open(OUT/"results_part1.json", "w"), indent=1)
print(json.dumps(R, indent=1))
