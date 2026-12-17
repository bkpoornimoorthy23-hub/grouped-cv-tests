"""Graphical abstract: three findings in three small panels, drawn from the summary tables.

(a) A variable that encodes only region identity, judged useful by four fold-level tests under random and
    region-blocked folds (sim_summary.csv, cell C_label).
(b) Detection of a real effect of beta = 0.13 under region-blocked folds by the paired and the corrected t-test
    (sim_summary.csv, cell C_power_b).
(c) False alarms of the region-level sign-flip test (five-fold CV repeated twice) and of the repeat-augmented test
    (five-fold CV repeated ten times) by number of regions, 7.5 records per region (gsim_summary.csv).
Output: summary/Graphical_abstract.png
"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from figstyle import apply_figure_style
os.chdir(os.path.join(HERE, "..", "outputs"))
apply_figure_style(sizes=(11, 10, 9))
S = pd.read_csv("summary/sim_summary.csv"); G = pd.read_csv("summary/gsim_summary.csv", keep_default_na=False)
G["rate"] = G.rate.astype(float); G["lo"] = G.lo.astype(float); G["hi"] = G.hi.astype(float)
RED, BLUE, GREY, PURPLE, GREEN = "#C44E52", "#1F4E89", "#8C8C8C", "#6A3D9A", "#2E7D32"

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.25], wspace=0.55))
# (a)
lab = S[S.cell == "C_label"].drop_duplicates(["scheme", "test"])
tests = ["Paired t (naive)", "Wilcoxon", "Sign test", "Corrected t"]; short = ["Paired t", "Wilcoxon", "Sign", "Corrected t"]
x = np.arange(len(tests)); w = 0.38
for i, (sch, col, nm) in enumerate([("random", RED, "random folds"), ("region-blocked", BLUE, "region-blocked folds")]):
    v = [100 * float(lab[(lab.scheme == sch) & (lab.test == t)].rate.iloc[0]) for t in tests]
    axs[0].bar(x + (i - 0.5) * w, v, w, color=col, label=nm)
    if sch == "region-blocked":
        for xi, vv in zip(x, v): axs[0].text(xi + (i - 0.5) * w, vv + 1.5, f"{vv:.0f}", ha="center", va="bottom", fontsize=8, color=BLUE)
axs[0].set_xticks(x, short, rotation=30, ha="right"); axs[0].set_ylim(0, 132); axs[0].set_yticks([0, 20, 40, 60, 80, 100]); axs[0].set_ylabel("Replicates (%)")
axs[0].set_title("A fake region label is\njudged useful", loc="left"); axs[0].legend(loc="upper right", fontsize=9, handlelength=1, ncol=1)
# (b)
pw = S[(S.cell == "C_power_b") & (S.scheme == "region-blocked") & (S.beta.round(2) == 0.13)].drop_duplicates("test")
v = [100 * float(pw[pw.test == t].rate.iloc[0]) for t in ["Paired t (naive)", "Corrected t"]]
axs[1].bar([0, 1], v, 0.6, color=[GREY, BLUE])
for i, vv in enumerate(v): axs[1].text(i, vv + 2, f"{vv:.0f}%", ha="center", va="bottom")
axs[1].set_xticks([0, 1], ["Paired t", "Corrected t"]); axs[1].set_ylim(0, 105); axs[1].set_ylabel("Real gains detected (%)")
axs[1].set_title("The corrected t-test\nis too cautious", loc="left")
# (c)
def rate(var, test):
    q = G[(G.variant == var) & (G.cell == "null") & (G.test == test)]
    return (100 * q.rate.iloc[0], 100 * q.lo.iloc[0], 100 * q.hi.iloc[0]) if len(q) else None
sf = [(n, rate(v, "NEW region sign-flip")) for n, v in [(400, "base"), (1000, "dense1000"), (2000, "dense2000"), (4000, "dense4000")]]
au = [(n, rate(v, "NEW repeat-augmented")) for n, v in [(400, "r10"), (4000, "dense4000r10")]]
for pts, col, mk, nm in [(sf, RED, "o", "sign-flip, 2 repeats"), (au, GREEN, "s", "repeat-augmented, 10 repeats")]:
    pts = [(n, r) for n, r in pts if r is not None]
    if not pts: continue
    xs = [n for n, _ in pts]; ys = [r[0] for _, r in pts]
    axs[2].errorbar(xs, ys, yerr=[[r[0] - r[1] for _, r in pts], [r[2] - r[0] for _, r in pts]], fmt="-" + mk, color=col, ms=6, lw=1.5, capsize=0, label=nm)
axs[2].axhline(5, ls="--", color="#555555", lw=0.8); axs[2].text(4300, 5.3, "5%", va="bottom", ha="right", fontsize=9, color="#555555")
axs[2].set_xscale("log"); axs[2].set_xticks([400, 1000, 2000, 4000], ["400", "1,000", "2,000", "4,000"]); axs[2].minorticks_off()
axs[2].set_xlabel("Held-out regions"); axs[2].set_ylabel("False alarms (%)"); axs[2].set_ylim(0, max(25, axs[2].get_ylim()[1]))
axs[2].set_title("Tests on held-out regions\nneed CV repeats", loc="left"); axs[2].legend(loc="upper left", fontsize=9, handlelength=1.5)
fig.savefig("summary/Graphical_abstract.png", dpi=300)
print("graphical abstract written")
