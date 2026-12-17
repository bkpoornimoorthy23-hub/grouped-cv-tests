"""Real-data example with ten CV repeats: the repeat-augmented unit-level test on CY-Bench maize.

Same data, models and comparisons as 05_real_example.py (800 regions, numpy seed 2027). Five-fold CV repeated ten
times (fold seeds 1-10) under region-blocked folds (unit: region) and country-blocked folds (unit: country). For each
repeat r the out-of-fold squared-error gain of B over A is averaged within each unit; with d_gr the gain of unit g in
repeat r, D_r its mean over units and d_g its mean over repeats, the test statistic is mean(D_r) divided by
sqrt(var(d_g)/G + var(D_r)/R), referred to a t distribution with Welch-Satterthwaite degrees of freedom.
The corrected repeated k-fold t-test on the 50 fold R² differences is reported alongside. Output: real_example_repeats.csv
"""
import os, sys, numpy as np, pandas as pd
from scipy import stats
from xgboost import XGBRegressor
from sklearn.model_selection import GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from config import WORK
OUTDIR = os.path.join(HERE, "..", "outputs", "summary"); os.makedirs(OUTDIR, exist_ok=True); os.chdir(OUTDIR)
cb = pd.read_csv(WORK + "/.cache/cybench/cybench_season_features.csv"); cb = cb[(cb.crop == "maize") & (cb["yield"] > 0)]
rng = np.random.default_rng(2027)
regs = rng.choice(cb.adm_id.unique(), 800, replace=False); c = cb[cb.adm_id.isin(regs)].reset_index(drop=True)
WS = ["tavg_mean", "tmax_mean", "tmax_days_gt30", "prec_total", "rad_mean", "cwb_total", "et0_total",
      "ssm_mean", "rsm_mean", "awc", "bulk_density", "drainage_class", "year"]
SAT = ["ndvi_mean", "ndvi_max", "ndvi_p90", "fpar_mean", "fpar_max"]
XA_all = pd.get_dummies(c[["country"]], dtype=float).join(c[WS]); y = c["yield"].values; n = len(y)
lab = np.random.default_rng(11).uniform(size=c.adm_id.nunique())
XL_all = XA_all.assign(region_label=c.adm_id.map(pd.Series(lab, index=c.adm_id.unique())).values)
XS_all = XA_all.join(c[SAT])
R, K = 10, 5

def model(): return XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, n_jobs=1, verbosity=0)
def r2(yt, p): return 1 - ((yt - p) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
def cv(X, groups):
    sc, sq = [], np.zeros((R, n))
    for r in range(R):
        for tr, te in GroupKFold(K, shuffle=True, random_state=r + 1).split(np.arange(n), groups=groups):
            p = model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te]); sc.append(r2(y[te], p)); sq[r, te] = (y[te] - p) ** 2
    return np.array(sc), sq

rows = []
for scheme in ["region", "country"]:
    keep = [col for col in XA_all.columns if not (scheme == "country" and col.startswith("country_"))]
    XA = XA_all[keep]; XS = XS_all[keep + SAT]; XL = XL_all[keep + ["region_label"]]
    units = (c.adm_id if scheme == "region" else c.country).values
    sA, qA = cv(XA, units)
    for comp, XB in [("satellite", XS), ("label", XL)]:
        sB, qB = cv(XB, units); d = sB - sA; k = len(d)
        dgr = np.array([pd.Series(qA[r] - qB[r]).groupby(units).mean().values for r in range(R)])
        Dr = dgr.mean(1); dg = dgr.mean(0); G = len(dg)
        v_data = dg.var(ddof=1) / G; v_part = Dr.var(ddof=1) / R; v = v_data + v_part
        df = v ** 2 / (v_data ** 2 / (G - 1) + v_part ** 2 / (R - 1))
        rows.append(dict(scheme=scheme, comparison=comp, n_units=G, mean_unit_gain=dg.mean(), pos_units=int((dg > 0).sum()),
                         v_data=v_data, v_part=v_part, df_aug=df, p_aug=2 * stats.t.sf(abs(Dr.mean() / np.sqrt(v)), df),
                         mean_gain_r2=d.mean(), p_corrected_t=2 * stats.t.sf(abs(d.mean() / np.sqrt((1 / k + 1 / (K - 1)) * d.var(ddof=1))), k - 1)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("real_example_repeats.csv", index=False)
