"""Figures and table for Task 3 (scenario sampling). Vector output (PDF + SVG) at final IEEE size.

Run from the repository root after scripts/03_sample_scenarios.py:  python scripts/plot_03_scenarios.py
"""
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.outage import OutageTracer  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "TeX Gyre Termes"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "pdf.fonttype": 42, "svg.fonttype": "none",
})
COL_W, PAGE_W = 3.5, 7.16
# One meaning per color (same as Task 2): orange = PV, gray = background / not PV, red = failed pole.
C_PV, C_NOPV, C_FAIL, C_SUB = "#d95f02", "#9e9e9e", "#d62728", "black"
C_LIVE, C_DEAD = "0.1", "0.72"
SPLIT_C = {"train": "#08519c", "val": "#4292c6", "test": "#9ecae1"}   # splits: shades of one hue
SPLIT_L = {"train": "Train", "val": "Validation", "test": "Test"}
FEEDERS, SPLITS = ["S1", "S2", "S3"], ["train", "val", "test"]

ST, SC = ROOT / "data/static", ROOT / "data/scenarios"
FIG, TAB = ROOT / "results/figures", ROOT / "results/tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

import yaml  # noqa: E402
CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
FW = CFG["outages"]["feeder_weights"]

bi = pd.read_csv(ST / "bus_index.csv")
br = pd.read_csv(ST / "branches.csv")
poles = pd.read_csv(ST / "poles.csv").set_index("pole_id")
pairs = pd.read_csv(ST / "pv_load_pairs.csv")
sc = pd.read_csv(SC / "scenarios.csv")
KB = CFG["outages"]["k_bins"]
sc["k_bin"] = pd.cut(sc.k, [KB[0][0] - 0.5] + [hi + 0.5 for _, hi in KB],
                     labels=[f"{lo}-{hi}" for lo, hi in KB]).astype(str)
tracer = OutageTracer(ST)

lat0, lon0 = bi.latitude.mean(), bi.longitude.mean()
kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
bx, by = ((bi.longitude - lon0) * kx).values, ((bi.latitude - lat0) * ky).values
poles["x"], poles["y"] = (poles.longitude - lon0) * kx, (poles.latitude - lat0) * ky


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)


# =================================================================== Fig. 1: scenario mix
fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.15), layout="constrained",
                        gridspec_kw={"width_ratios": [1.25, 0.9, 1.25]})

# (a) failed poles per scenario, stacked by split, with the four sampling bins marked
ax = axs[0]
ks = np.arange(1, 13)
bottom = np.zeros(12)
for s in SPLITS:
    c = sc[sc.split == s].k.value_counts().reindex(ks, fill_value=0).values
    ax.bar(ks, c, bottom=bottom, color=SPLIT_C[s], width=0.8, label=SPLIT_L[s], linewidth=0)
    bottom += c
for b in [3.5, 6.5, 9.5]:
    ax.axvline(b, color="0.5", lw=0.5, ls=(0, (2, 2)))
for lo, hi in CFG["outages"]["k_bins"]:
    ax.text((lo + hi) / 2, bottom.max() * 1.13, f"{lo}–{hi}", ha="center", va="bottom", fontsize=7, color="0.3")
ax.set_ylim(0, bottom.max() * 1.3)
ax.set_xticks(ks)
ax.set_xlabel("Failed poles per scenario, $k$")
ax.set_ylabel("Scenarios")
ax.set_title("(a)", loc="left", fontsize=8)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, frameon=False, handlelength=1.0,
          columnspacing=0.8)

# (b) feeder share of failed poles, by split, with the target share as a black tick
ax = axs[1]
w = 0.26
share = sc.groupby("split")[["n_S1", "n_S2", "n_S3"]].sum()
share = share.div(share.sum(axis=1), axis=0).loc[SPLITS]
for i, s in enumerate(SPLITS):
    ax.bar(np.arange(3) + (i - 1) * w, 100 * share.loc[s].values, width=w, color=SPLIT_C[s], linewidth=0)
for j, f in enumerate(FEEDERS):
    ax.plot([j - 1.6 * w, j + 1.6 * w], [100 * FW[f]] * 2, color="black", lw=0.9)
ax.set_xticks(range(3), FEEDERS)
ax.set_ylim(0, 50)
ax.set_xlabel("Feeder")
ax.set_ylabel("Share of failed poles (%)")
ax.set_title("(b)", loc="left", fontsize=8)
ax.legend(handles=[Line2D([], [], color="black", lw=0.9)], labels=["Target"], loc="upper center",
          bbox_to_anchor=(0.5, -0.27), frameon=False, handlelength=1.2)

# (c) base load cut off per scenario by k bin (log scale), with the share of scenarios cutting off PV homes
ax = axs[2]
order = [f"{lo}-{hi}" for lo, hi in CFG["outages"]["k_bins"]]
pos = sc[sc.base_load_kw_cut > 0]
data = [pos[pos.k_bin == b].base_load_kw_cut.values for b in order]
bp = ax.boxplot(data, positions=range(4), widths=0.5, whis=(5, 95), showfliers=False, patch_artist=True,
                medianprops=dict(color="black", lw=0.9), boxprops=dict(facecolor="0.88", edgecolor="0.3", lw=0.6),
                whiskerprops=dict(color="0.3", lw=0.6), capprops=dict(color="0.3", lw=0.6))
total_kw = pd.read_csv(ST / "loads.csv").kw.sum()
ax.axhline(total_kw, color="0.3", lw=0.6, ls=(0, (2, 2)))
ax.text(-0.42, total_kw * 0.85, "Total load", ha="left", va="top", fontsize=7, color="0.3")
ax.set_yscale("log")
ax.set_ylim(3, total_kw * 9)
for i, b in enumerate(order):
    f = 100 * (sc[sc.k_bin == b].pv_homes_cut > 0).mean()
    ax.text(i, total_kw * 1.6, f"{f:.0f}%", ha="center", va="bottom", fontsize=7, color=C_PV)
ax.set_xticks(range(4), [b.replace("-", "–") for b in order])
ax.set_xlabel("$k$ bin")
ax.set_ylabel("Base load cut off (kW)")
ax.set_title("(c)", loc="left", fontsize=8)
leg = ax.legend(handles=[Line2D([], [], ls="none")], labels=["Orange: scenarios cutting off PV homes (%)"],
                loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, handlelength=0, handletextpad=0)
leg.get_texts()[0].set_color(C_PV)
save(fig, "fig_scenario_mix")

# =================================================================== Fig. 2: example outages
closed = br[br.normal_status == 1].copy()
child_idx = closed.child_bus.map(dict(zip(bi.bus, bi.idx))).values
seg_all = np.stack([np.c_[bx[closed.idx1], by[closed.idx1]], np.c_[bx[closed.idx2], by[closed.idx2]]], axis=1)
pv_idx = pairs.idx.values


def outage(row):
    ps = row.failed_poles.split(";")
    dead = tracer.dead_mask(ps)
    return ps, dead, dead[child_idx]


def bbox(row, pad=0.18):
    ps, dead, _ = outage(row)
    xs = np.r_[bx[dead], poles.loc[ps, "x"]]
    ys = np.r_[by[dead], poles.loc[ps, "y"]]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    half = max(x1 - x0, (y1 - y0) * 1.3, 0.25) / 2 * (1 + pad)   # zoom panels are 1.3 wide : 1 high
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - half, cx + half, cy - half / 1.3, cy + half / 1.3


def extent(row):
    x0, x1, y0, y1 = bbox(row, pad=0)
    return x1 - x0


nf = (sc[["n_S1", "n_S2", "n_S3"]] > 0).sum(axis=1)
cand = {
    "small": sc[(sc.k == 1) & (sc.pv_homes_cut == 0) & (sc.customers_cut >= 8)],
    "pv": sc[(sc.k == 2) & (nf == 1) & sc.pv_homes_cut.between(2, 15) & sc.customers_cut.between(10, 150)],
    "two": sc[(sc.k == 3) & (nf >= 2) & sc.customers_cut.between(30, 200) & (sc.pv_homes_cut > 0)],
}
picks = []
for key, c in cand.items():
    c = c.assign(ext=[extent(r) for r in c.itertuples()])
    if key == "two":
        c = c.sort_values("ext")
        picks.append(c.iloc[len(c) // 3])            # a two-feeder case that is not too spread out
    elif key == "small":
        picks.append(c.sort_values("customers_cut").iloc[-1])   # the largest k = 1 outage without PV homes
    else:
        picks.append(c.sort_values("ext").iloc[len(c) // 2])

fig, axs = plt.subplots(2, 3, figsize=(PAGE_W, 4.45), layout="constrained",
                        gridspec_kw={"height_ratios": [1.0, 0.95]})
src = bi[bi.is_source]
for j, row in enumerate(picks):
    ps, dead, dead_e = outage(row)
    pv_cut = pv_idx[dead[pv_idx]]
    for i, ax in enumerate(axs[:, j]):
        zoom = i == 1
        lw_live, lw_dead = (0.6, 1.4) if zoom else (0.22, 0.9)
        ax.add_collection(LineCollection(seg_all[~dead_e], colors=C_LIVE, linewidths=lw_live, zorder=1))
        ax.add_collection(LineCollection(seg_all[dead_e], colors=C_DEAD, linewidths=lw_dead, zorder=2))
        if len(pv_cut):
            ax.scatter(bx[pv_cut], by[pv_cut], marker="s", s=10 if zoom else 4, c=C_PV, linewidths=0, zorder=3)
        ax.scatter(poles.loc[ps, "x"], poles.loc[ps, "y"], s=55 if zoom else 30, facecolors="none",
                   edgecolors=C_FAIL, linewidths=1.0 if zoom else 0.8, zorder=4)
        ax.scatter(bx[src.idx], by[src.idx], marker="^", s=26, c=C_SUB, linewidths=0, zorder=5)
        ax.set_aspect("equal")
        ax.tick_params(length=2, pad=1)
        x0, x1, y0, y1 = bbox(row)
        if zoom:
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_xlabel("East (km)")
        else:
            ax.set_xlim(bx.min() - 0.4, bx.max() + 0.4)
            ax.set_ylim(by.min() - 0.4, by.max() + 0.4)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="black", lw=0.7, zorder=6))
            if j == 0:
                offs = {"S1": (-11, -3), "S2": (-4, -10), "S3": (5, -3)}
                for r in src.itertuples():
                    ax.annotate(r.feeder, (bx[r.idx], by[r.idx]), xytext=offs[r.feeder], textcoords="offset points",
                                fontsize=7, bbox=dict(fc="white", ec="none", pad=0.3))
            k = int(row.k)
            pv_txt = f", {int(row.pv_homes_cut)} PV homes" if row.pv_homes_cut else ", no PV homes"
            ax.set_title(f"({'abc'[j]}) $k$ = {k}: {int(row.customers_cut)} customers{pv_txt}\n"
                         f"{row.base_load_kw_cut:,.0f} kW base load cut off", fontsize=8)
        if j == 0:
            ax.set_ylabel("North (km)")
handles = [Line2D([], [], color=C_LIVE, lw=0.8), Line2D([], [], color=C_DEAD, lw=1.6),
           Line2D([], [], ls="none", marker="o", mfc="none", mec=C_FAIL, ms=6, mew=1.0),
           Line2D([], [], ls="none", marker="s", color=C_PV, ms=3.5),
           Line2D([], [], ls="none", marker="^", color=C_SUB, ms=5), Rectangle((0, 0), 1, 1, fill=False, ec="black")]
labels = ["Energized line", "De-energized line", "Failed pole", "PV home cut off", "Substation", "Zoomed area"]
fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False, handlelength=1.6, columnspacing=1.2)
save(fig, "fig_example_outages")
pd.DataFrame(picks)[["scenario_id", "split", "k", "failed_poles", "customers_cut", "base_load_kw_cut",
                     "pv_homes_cut"]].to_csv(FIG / "fig_example_outages_scenarios.csv", index=False)

# =================================================================== Table: scenarios by split
rows = []
for s in SPLITS:
    d = sc[sc.split == s]
    rows.append({"Split": SPLIT_L[s], "Scenarios": len(d), "PV-targeted": int(d.pv_targeted.sum()),
                 "Distinct poles": len(set(";".join(d.failed_poles).split(";"))),
                 "Median load cut off (kW)": round(d.base_load_kw_cut.median()),
                 "Cutting off PV homes (\\%)": round(100 * (d.pv_homes_cut > 0).mean())})
tab = pd.DataFrame(rows)
tab.to_csv(TAB / "tab_scenarios_by_split.csv", index=False)
cols = ["Split", "Scen-\\\\arios", "PV-tar-\\\\geted", "Distinct\\\\poles",
        "Median load\\\\cut (kW)", "Cutting PV\\\\homes (\\%)"]
lines = ["\\begin{table}[!t]", "\\caption{Synthetic Pole-Failure Scenarios by Split}", "\\label{tab:scenarios}",
         "\\centering", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{lrrrrr}", "\\toprule",
         " & ".join("\\shortstack{" + c + "}" if "\\\\" in c else c for c in cols) + " \\\\", "\\midrule"]
for r in tab.itertuples(index=False):
    lines.append(f"{r[0]} & {r[1]} & {r[2]} & {r[3]:,} & {r[4]:,} & {r[5]} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
(TAB / "tab_scenarios_by_split.tex").write_text("\n".join(lines) + "\n")
print(tab.to_string(index=False))
print(pd.DataFrame(picks)[["scenario_id", "k", "customers_cut", "base_load_kw_cut", "pv_homes_cut"]])
