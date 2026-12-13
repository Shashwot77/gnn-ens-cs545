"""Reduced-graph experiment: figures and table. Vector output at final IEEE size.

  fig_reduced_graph      a part of the system before and after merging the customer chains
  fig_reduced_training   validation loss and validation ENS error per epoch
  fig_reduced_test       test results: predicted vs true ENS, error by k bin, reach of the nearest visible signal
  fig_reduced_risk       ENS spread over the 100 PV futures, true vs predicted (if the risk analysis was run)
  tab_reduced_test       losses on train / validation / test and test errors

Run from the repository root after r1-r3:  python scripts/plot_r_reduced.py
"""
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "TeX Gyre Termes"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "pdf.fonttype": 42, "svg.fonttype": "none",
})
COL_W, PAGE_W = 3.5, 7.16
CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
P_, RD, EV = CFG["paths"], CFG["reduced"], CFG["evaluation"]
ST = ROOT / P_["static_dir"]
RUNS, EVAL, FIG = ROOT / RD["runs_dir"], ROOT / RD["eval_dir"], ROOT / RD["figures_dir"]
TAB = FIG.parent / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
FLOOR = float(EV["rel_error_floor_kwh"])
KB = CFG["outages"]["k_bins"]
K_ORDER = [f"{lo}-{hi}" for lo, hi in KB]
# Colors as in the earlier figures: orange = PV, gray = background, transformer green, service gray.
C_PV, C_TR, C_SUB = "#d95f02", "#1b7837", "black"


def protect_original_results():
    """Stop if any reduced-graph path points at the original project's data, runs or results."""
    originals = {ROOT / CFG["paths"]["processed_dir"], ROOT / CFG["training"]["runs_dir"],
                 ROOT / CFG["evaluation"]["eval_dir"], ROOT / CFG["paths"]["figures_dir"],
                 ROOT / CFG["paths"]["tables_dir"], ROOT / CFG["paths"]["checks_dir"]}
    originals = {p.resolve() for p in originals}
    mine = [ROOT / CFG["reduced"][k] for k in ["runs_dir", "eval_dir", "figures_dir"]] + \
           [(ROOT / CFG["reduced"]["store_file"]).parent]
    for p in mine:
        if p.resolve() in originals:
            raise SystemExit(f"refusing to write to {p}: it is one of the original project folders. "
                             "Use separate paths in the `reduced` section of the config.")


protect_original_results()


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)


runs = sorted(p for p in RUNS.glob("*_s*") if (p / "summary.json").exists())
keep = RD.get("plot_runs")                     # runs to show (config reduced.plot_runs)
if not keep:                                   # default: the runs trained with the improved recipe (tag _v2)
    keep = [p.name for p in runs if p.name.endswith("_v2")]
if keep:
    missing = [r for r in keep if not (RUNS / r / "summary.json").exists()]
    if missing:
        raise SystemExit(f"plot_runs not found in {RUNS}: {missing}")
    runs = [RUNS / r for r in keep]
if not runs:
    raise SystemExit(f"no finished runs in {RUNS}")
print("plotting runs:", ", ".join(p.name for p in runs))
SUMM = {p.name: json.loads((p / "summary.json").read_text()) for p in runs}
# main run (scatter panel): the risk run if it exists, else the first GINE run
main = RUNS / RD["risk_run"] if RD["risk_run"] in SUMM else \
    next((p for p in runs if SUMM[p.name]["model"] == "gine"), runs[0])
# One color per model (GINE black, DeepSets blue); line style per training recipe.
C_DEEPSETS = "#2166ac"                          # blue: DeepSets
C_DEEPSETS_ALL = "#6baed6"                      # light blue: DeepSets with every flag visible (original graph)
MODEL_STYLE = {"gine": ("GINE", "black"), "deepsets": ("DeepSets (no edges)", C_DEEPSETS), "mlp": ("Pooled MLP", "0.55")}


def run_style(name):
    """Label, color and line style of a run: solid = cosine LR + EMA recipe, dotted = first run (constant LR)."""
    s = SUMM[name]
    lab, c = MODEL_STYLE.get(s["model"], (s["model"], "0.3"))
    if s["model"] == "gine":
        lab += f", {s['num_layers']} layers"
    if s.get("graph") == "original":
        lab += ", all flags visible"
        c = C_DEEPSETS_ALL if s["model"] == "deepsets" else "0.45"
    elif any(SUMM[r].get("graph") == "original" for r in SUMM):
        lab += ", customer flags hidden"
    rec = s.get("recipe") or {}
    if rec.get("lr_schedule") == "cosine":
        return lab, c, "-"
    return lab + " (first run, constant LR)", c, (0, (1, 1.2))


# =================================================================== Fig. 1: graph before and after merging
bi = pd.read_csv(ST / "bus_index.csv")
br = pd.read_csv(ST / "branches.csv")
rn = pd.read_csv(ROOT / Path(RD["store_file"]).parent / "reduced_nodes.csv")
lat0, lon0 = bi.latitude.mean(), bi.longitude.mean()
kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
bx, by = ((bi.longitude - lon0) * kx).to_numpy(), ((bi.latitude - lat0) * ky).to_numpy()
closed = br[br.normal_status == 1]
node = rn.node.to_numpy()
merged_bus = rn.node_is_merged.to_numpy()
# position of each reduced node: its top bus (L, or X when L is shared) = the member with the smallest depth
depth = bi.depth.to_numpy()
top = pd.Series(np.arange(len(bi))).groupby(node).apply(lambda s: s.iloc[np.argmin(depth[s.to_numpy()])])
nx_, ny_ = bx[top.to_numpy()], by[top.to_numpy()]
is_merged_node = pd.Series(merged_bus).groupby(node).first().to_numpy()
pv_node = pd.Series(bi.has_pv.to_numpy()).groupby(node).max().to_numpy()

# zoom window: around a lateral with many customers (densest 0.6 km box of load buses on feeder S1)
lb = np.flatnonzero(bi.has_load & (bi.feeder == "S1"))
cnt = [((np.abs(bx[lb] - bx[i]) < 0.3) & (np.abs(by[lb] - by[i]) < 0.22)).sum() for i in lb]
c0 = lb[int(np.argmax(cnt))]
Z = (bx[c0] - 0.3, bx[c0] + 0.3, by[c0] - 0.22, by[c0] + 0.22)


def inz(x, y):
    return (x > Z[0]) & (x < Z[1]) & (y > Z[2]) & (y < Z[3])


fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.75), layout="constrained", sharex=True, sharey=True)
ax = axs[0]
for t, c, lw in [("overhead_line", "0.15", 0.9), ("underground_line", "#7b3294", 0.9), ("transformer", C_TR, 1.2),
                 ("service_line", "0.6", 0.8), ("switch", "0.15", 0.9)]:
    d = closed[closed.device_type == t]
    seg = np.stack([np.c_[bx[d.idx1], by[d.idx1]], np.c_[bx[d.idx2], by[d.idx2]]], axis=1)
    ax.add_collection(LineCollection(seg, colors=c, linewidths=lw, zorder=1))
m = inz(bx, by)
role = np.where(bi.has_load, 2, np.where(bi.idx.isin(bi.parent_bus.map(dict(zip(bi.bus, bi.idx)))[bi.has_load]), 1, 0))
ax.scatter(bx[m & (role == 0)], by[m & (role == 0)], s=4, c="0.55", linewidths=0, zorder=2)
ax.scatter(bx[m & (role == 1)], by[m & (role == 1)], s=6, c=C_TR, linewidths=0, zorder=2)
ax.scatter(bx[m & (role == 2)], by[m & (role == 2)], s=10, c="black", linewidths=0, zorder=3)
ax.set_title(f"(a) Original graph: {len(bi):,} buses", loc="left", fontsize=8)
ax.legend([Line2D([], [], color="0.15", lw=0.9), Line2D([], [], color=C_TR, lw=1.2), Line2D([], [], color="0.6", lw=0.8),
           Line2D([], [], ls="none", marker="o", color="black", ms=3), Line2D([], [], ls="none", marker="o", color=C_TR, ms=2.5),
           Line2D([], [], ls="none", marker="o", color="0.55", ms=2)],
          ["Primary line", "Transformer (L–X)", "Service line (X–SX)", "SX bus (load)", "X bus", "Other bus"],
          loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, handlelength=1.4, columnspacing=1.0)

ax = axs[1]
d = closed
u, v = node[d.idx1.to_numpy()], node[d.idx2.to_numpy()]
keep = u != v
seg = np.stack([np.c_[nx_[u[keep]], ny_[u[keep]]], np.c_[nx_[v[keep]], ny_[v[keep]]]], axis=1)
ax.add_collection(LineCollection(seg, colors="0.15", linewidths=0.9, zorder=1))
mm = inz(nx_, ny_)
ax.scatter(nx_[mm & ~is_merged_node], ny_[mm & ~is_merged_node], s=4, c="0.55", linewidths=0, zorder=2)
ax.scatter(nx_[mm & is_merged_node & (pv_node == 0)], ny_[mm & is_merged_node & (pv_node == 0)], s=16,
           facecolors="white", edgecolors="black", linewidths=0.7, zorder=3)
ax.scatter(nx_[mm & is_merged_node & (pv_node == 1)], ny_[mm & is_merged_node & (pv_node == 1)], s=16,
           facecolors="white", edgecolors=C_PV, linewidths=0.9, zorder=3)
n_nodes = int(node.max() + 1)
ax.set_title(f"(b) Reduced graph: {n_nodes:,} nodes", loc="left", fontsize=8)
ax.legend([Line2D([], [], color="0.15", lw=0.9),
           Line2D([], [], ls="none", marker="o", mfc="white", mec="black", ms=4, mew=0.7),
           Line2D([], [], ls="none", marker="o", mfc="white", mec=C_PV, ms=4, mew=0.9),
           Line2D([], [], ls="none", marker="o", color="0.55", ms=2)],
          ["Remaining edge", "Customer node (SX+X+L), no flag", "Customer node with rooftop PV", "Other bus (flag kept)"],
          loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, handlelength=1.4, columnspacing=1.0)
for ax in axs:
    ax.set_xlim(Z[0], Z[1])
    ax.set_ylim(Z[2], Z[3])
    ax.set_aspect("equal")
    ax.set_xlabel("East (km)")
    ax.tick_params(length=2, pad=1)
axs[0].set_ylabel("North (km)")
save(fig, "fig_reduced_graph")

# =================================================================== Fig. 2: training curves
fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.2), layout="constrained")
for p in runs:
    s = SUMM[p.name]
    h = pd.read_csv(p / "history.csv")
    _, c, ls = run_style(p.name)
    for ax, col in zip(axs, ["val_loss", "val_mae_ens_kwh"]):
        ax.plot(h.epoch, h[col], color=c, ls=ls, lw=0.8)
        ax.plot(s["best_epoch"], h[col].iloc[s["best_epoch"] - 1], "o", color=c, ms=2.5)
for ax, lab, t in zip(axs, ["Validation loss (MSE of log1p)", "Validation ENS MAE (kWh)"], ["(a)", "(b)"]):
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(lab)
    ax.set_title(t, loc="left", fontsize=8)
handles, labels = [], []
for p in runs:
    lab, c, ls = run_style(p.name)
    handles.append(Line2D([], [], color=c, ls=ls, lw=1.0))
    labels.append(lab)
handles.append(Line2D([], [], ls="none", marker="o", color="black", ms=2.5))
labels.append("Best epoch (weights kept)")
fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False)
save(fig, "fig_reduced_training")

# =================================================================== Fig. 3: test results
t = pd.read_csv(EVAL / main.name / "test_predictions.csv")
t["kb"] = pd.cut(t.k, [KB[0][0] - 0.5] + [hi + 0.5 for _, hi in KB], labels=K_ORDER).astype(str)
rel = (t.ens_kwh_pred - t.ens_kwh_true).abs() / np.maximum(t.ens_kwh_true, FLOOR) * 100
chk = json.loads((FIG.parent / "checks.json").read_text())
fig, axs = plt.subplots(1, 2, figsize=(PAGE_W, 2.6), layout="constrained", gridspec_kw={"width_ratios": [1, 1.4]})
ax = axs[0]
lo, hi = 3, 3e4
xx = np.logspace(np.log10(lo), np.log10(hi), 50)
ax.fill_between(xx, xx * 0.8, xx * 1.2, color="0.9", lw=0)
ax.plot(xx, xx, color="0.4", lw=0.6)
zero = t.ens_kwh_true < 1
ax.scatter(t.ens_kwh_true[~zero], t.ens_kwh_pred[~zero], s=2.5, c="black", linewidths=0, alpha=0.6)
ax.scatter(np.full(zero.sum(), lo * 1.15), np.clip(t.ens_kwh_pred[zero], lo * 1.15, None), marker="x", s=12,
           c="0.3", linewidths=0.7, clip_on=False)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect("equal")
ax.set_xlabel("True ENS (kWh)")
ax.set_ylabel("Predicted ENS (kWh)")
ax.set_title("(a)", loc="left", fontsize=8)
ax = axs[1]
xs = np.arange(len(K_ORDER))
for p in runs:
    f = EVAL / p.name / "test_predictions.csv"
    if not f.exists():
        continue
    tt = pd.read_csv(f)
    kb = pd.cut(tt.k, [KB[0][0] - 0.5] + [hi + 0.5 for _, hi in KB], labels=K_ORDER).astype(str)
    rr = (tt.ens_kwh_pred - tt.ens_kwh_true).abs() / np.maximum(tt.ens_kwh_true, FLOOR) * 100
    _, c, _ = run_style(p.name)
    ax.plot(xs, rr.groupby(kb).median().reindex(K_ORDER), color=c, marker="o", ms=3.5)
    ax.plot(xs, (rr > 20).groupby(kb).mean().reindex(K_ORDER) * 100, color=c, ls=(0, (4, 2)), marker="s", ms=3.5,
            mfc="white")
ax.set_xticks(xs, [k.replace("-", "–") for k in K_ORDER])
ax.set_xlabel("Failed poles per scenario, $k$")
ax.set_ylabel("Test error (%)")
ax.set_ylim(0, None)
ax.set_title("(b)", loc="left", fontsize=8)
handles = [Line2D([], [], color=run_style(p.name)[1], lw=1.0) for p in runs] + \
          [Line2D([], [], color="black", marker="o", ms=3.5),
           Line2D([], [], color="black", ls=(0, (4, 2)), marker="s", ms=3.5, mfc="white")]
labels = [run_style(p.name)[0] for p in runs] + ["Median relative error", "Samples off by > 20%"]
ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.27), frameon=False, ncol=2)
save(fig, "fig_reduced_test")

# =================================================================== Fig. 4: risk (if available)
rf_csv = EVAL / f"risk_{RD['risk_run']}.csv"
if rf_csv.exists():
    rdf = pd.read_csv(rf_csv)
    sc = pd.read_csv(ROOT / P_["scenarios_dir"] / "scenarios.csv").set_index("scenario_id")
    day = rdf[rdf.n_futures > 1].copy()
    day["pv_cut"] = sc.pv_homes_cut[day.scenario_id].to_numpy() > 0
    fig, ax = plt.subplots(figsize=(COL_W, 2.9), layout="constrained")
    lo2, hi2 = 0.1, 3e3
    xx = np.logspace(-1, np.log10(hi2), 20)
    ax.plot(xx, xx, color="0.4", lw=0.6)
    a = day[day.pv_cut]
    ax.scatter(np.clip(a.true_spread, lo2 * 1.2, None), a.pred_spread, s=6, c=C_PV, linewidths=0, zorder=3)
    b = day[~day.pv_cut]
    ax.scatter(np.full(len(b), lo2 * 1.2), np.clip(b.pred_spread, lo2, None), marker="x", s=10, c="0.35",
               linewidths=0.6, zorder=3, clip_on=False)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo2, hi2)
    ax.set_ylim(lo2, hi2)
    ax.set_xlabel("True ENS spread over PV futures (kWh)")
    ax.set_ylabel("Predicted ENS spread (kWh)")
    ax.legend([Line2D([], [], color="0.4", lw=0.6), Line2D([], [], ls="none", marker="o", color=C_PV, ms=2.5),
               Line2D([], [], ls="none", marker="x", color="0.35", ms=3.5, mew=0.6)],
              ["Equal spread", "Rooftop-PV homes cut off", "No PV home cut off (true spread 0)"],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    save(fig, "fig_reduced_risk")

# =================================================================== Figs. 5-6: error maps (as Task 6/7), main GINE run
# Error classes as in fig_training_map and fig_test_map: ordered shades of one hue, light = small, dark = large.
ERR_EDGES = [0, 5, 10, 20, 50, np.inf]
ERR_LABELS = ["< 5%", "5–10%", "10–20%", "20–50%", "≥ 50%"]
ERR_COLORS = plt.get_cmap("PuRd")(np.linspace(0.25, 1.0, len(ERR_LABELS)))
C_NN = "#1f4e9c"
sc_all = pd.read_csv(ROOT / P_["scenarios_dir"] / "scenarios.csv").set_index("scenario_id")
poles = pd.read_csv(ST / "poles.csv").set_index("pole_id")
lat0, lon0 = bi.latitude.mean(), bi.longitude.mean()
kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
mbx, mby = ((bi.longitude - lon0) * kx).values, ((bi.latitude - lat0) * ky).values
pole_x, pole_y = (poles.longitude - lon0) * kx, (poles.latitude - lat0) * ky
closed = br[br.normal_status == 1]
mseg = np.stack([np.c_[mbx[closed.idx1], mby[closed.idx1]], np.c_[mbx[closed.idx2], mby[closed.idx2]]], axis=1)
msrc = bi[bi.is_source]
MXL, MYL = (mbx.min() - 0.4, mbx.max() + 0.4), (mby.min() - 0.4, mby.max() + 0.4)
nn_hull = None
nn_file = ROOT / P_["raw_dir"] / "nn/new_neighborhood_audit.csv"
if nn_file.exists():
    from scipy.spatial import ConvexHull
    idx_of_bus = dict(zip(bi.bus, bi.idx))
    nn_idx = np.array([idx_of_bus[b] for b in pd.read_csv(nn_file).bus])
    pts = np.c_[mbx[nn_idx], mby[nn_idx]]
    nn_hull = pts[ConvexHull(pts).vertices]
    nn_hull = nn_hull.mean(0) + (nn_hull - nn_hull.mean(0)) * 1.12


def pole_errors(scn_err):
    """Each failed pole gets the mean relative error of the scenarios it fails in."""
    rows = [(p, e) for s, e in scn_err.items() for p in sc_all.failed_poles[s].split(";")]
    return pd.DataFrame(rows, columns=["pole_id", "err"]).groupby("pole_id").err.mean()


def draw_map(ax, pe, size):
    cls = np.digitize(pe.values, ERR_EDGES[1:-1])
    order = np.argsort(cls)                                           # large errors drawn on top
    ax.add_collection(LineCollection(mseg, colors="0.85", linewidths=0.3, zorder=1))
    if nn_hull is not None:
        ax.add_patch(Polygon(nn_hull, closed=True, fill=False, ec=C_NN, lw=0.7, ls=(0, (3, 1.5)), zorder=2))
    ax.scatter(pole_x[pe.index].values[order], pole_y[pe.index].values[order], s=size, c=ERR_COLORS[cls[order]],
               linewidths=0, zorder=3)
    ax.scatter(mbx[msrc.idx], mby[msrc.idx], marker="^", s=22, c=C_SUB, linewidths=0, zorder=4)
    ax.set_xlim(*MXL)
    ax.set_ylim(*MYL)
    ax.set_xlabel("East (km)")
    ax.tick_params(length=2, pad=1)


def map_legend_handles():
    return [Line2D([], [], ls="none", marker="o", color=c, ms=3.5) for c in ERR_COLORS] + \
           ([Line2D([], [], color=C_NN, lw=0.7, ls=(0, (3, 1.5)))] if nn_hull is not None else []) + \
           [Line2D([], [], ls="none", marker="^", color=C_SUB, ms=4.5)]


map_labels = ERR_LABELS + (["New Neighborhood"] if nn_hull is not None else []) + ["Substation"]

# training map: validation failed poles at epoch 1, an early epoch and the best epoch
vh_file = main / "val_history.npz"
if vh_file.exists():
    vh = np.load(vh_file, allow_pickle=True)
    pred, true = vh["ens_pred_kwh"], vh["ens_true_kwh"]                # [epochs, samples], [samples]
    best_ep = int(vh["best_epoch"])
    epochs = sorted({1, max(2, min(20, best_ep // 2)), best_ep})
    rel_ep = np.abs(pred - true[None]) / np.maximum(true[None], FLOOR) * 100
    sid = pd.Series(vh["scenario_id"])
    n = len(epochs)
    left, right, gap, bottom, top = 0.45, 0.08, 0.12, 0.75, 0.3
    w = (PAGE_W - left - right - (n - 1) * gap) / n
    hgt = w / ((MXL[1] - MXL[0]) / (MYL[1] - MYL[0]))
    H = bottom + hgt + top
    fig = plt.figure(figsize=(PAGE_W, H))
    axs = [fig.add_axes([(left + j * (w + gap)) / PAGE_W, bottom / H, w / PAGE_W, hgt / H]) for j in range(n)]
    for j, (ax, ep) in enumerate(zip(axs, epochs)):
        draw_map(ax, pole_errors(pd.Series(rel_ep[ep - 1]).groupby(sid).mean()), 5)
        if j:
            ax.tick_params(labelleft=False)
        tag = "best epoch" if ep == best_ep else "epoch"
        ax.set_title(f"({'abc'[j]}) {tag} {ep}: median error {np.median(rel_ep[ep - 1]):.0f}%", loc="left", fontsize=8)
    axs[0].set_ylabel("North (km)")
    fig.legend(map_legend_handles(), map_labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(map_labels),
               frameon=False, handlelength=1.0, columnspacing=1.2,
               title="Failed pole: mean |ENS error| / true ENS of its validation scenarios", title_fontsize=7)
    save(fig, "fig_reduced_training_map")
    print(f"fig_reduced_training_map from {main.name}: epochs {epochs}")
else:
    print(f"skip fig_reduced_training_map: {vh_file} not found")

# test map: held-out poles, mean relative error of their test scenarios
tp_file = EVAL / main.name / "test_predictions.csv"
if tp_file.exists():
    tm = pd.read_csv(tp_file)
    tm["rel"] = (tm.ens_kwh_pred - tm.ens_kwh_true).abs() / np.maximum(tm.ens_kwh_true, FLOOR) * 100
    pe = pole_errors(tm.groupby("scenario_id").rel.mean())
    left, right, bottom, top = 0.42, 0.06, 0.95, 0.08
    w = COL_W - left - right
    hgt = w / ((MXL[1] - MXL[0]) / (MYL[1] - MYL[0]))
    H = bottom + hgt + top
    fig = plt.figure(figsize=(COL_W, H))
    ax = fig.add_axes([left / COL_W, bottom / H, w / COL_W, hgt / H])
    draw_map(ax, pe, 7)
    ax.set_ylabel("North (km)")
    fig.legend(map_legend_handles(), map_labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False,
               handlelength=1.0, columnspacing=1.0,
               title="Held-out pole: mean relative ENS error of its test scenarios", title_fontsize=7)
    save(fig, "fig_reduced_test_map")
    print(f"fig_reduced_test_map from {main.name}: {len(pe)} held-out poles")
else:
    print(f"skip fig_reduced_test_map: {tp_file} not found (run r3_evaluate_reduced.py)")

# =================================================================== Table
met = pd.read_csv(EVAL / "metrics.csv")
rows = []
for r in [p.name for p in runs if p.name in set(met.run)]:
    g = met[met.run == r].set_index("split")
    te = g.loc["test"]
    if r not in SUMM:
        continue
    s = SUMM[r]
    rows.append({"Model": run_style(r)[0], "Params": f"{s['params']:,}", "Best epoch": f"{s['best_epoch']}/{s['epochs_run']}",
                 "Loss": " / ".join(f"{g.loss[x]:.3f}" for x in ["train", "val", "test"] if x in g.index),
                 "MAE": f"{te.mae_kwh:,.0f}", "RMSE": f"{te.rmse_kwh:,.0f}", "Bias": f"{te.bias_kwh:+,.0f}",
                 "R2": f"{te.r2:.4f}", "Median rel": f"{te.median_rel_err_pct:.1f}",
                 "Within 20": f"{te.within_20pct:.0f}", "PV MAE": f"{te.pv_mae_kwh:.1f}"})
tab = pd.DataFrame(rows)
tab.to_csv(TAB / "tab_reduced_test.csv", index=False)
cols = ["Model", "Params", "Best / last\\\\epoch", "Loss (MSE of log1p)\\\\train / val / test", "ENS MAE\\\\(kWh)", "ENS RMSE\\\\(kWh)",
        "ENS bias\\\\(kWh)", "ENS\\\\$R^2$", "Median rel.\\\\error (\\%)", "Within\\\\$\\pm$20\\% (\\%)",
        "PV served\\\\MAE (kWh)"]
lines = ["\\begin{table*}[!t]", "\\caption{Test-Set Errors on the Reduced Graph (Customer Chains Merged, Flag Hidden)}",
         "\\label{tab:reduced}", "\\centering", "\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{lrrcrrrrrrr}",
         "\\toprule", " & ".join("\\shortstack{" + c + "}" if "\\\\" in c else c for c in cols) + " \\\\", "\\midrule"]
for r in tab.itertuples(index=False):
    lines.append(" & ".join(str(v) for v in r) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
(TAB / "tab_reduced_test.tex").write_text("\n".join(lines) + "\n")
print(tab.to_string(index=False))

# =================================================================== Control: DeepSets with every flag visible
# Separate figure and table for reduced.control_run (original graph, flag on every bus, no edges).
ctrl = RD.get("control_run")
if ctrl:
    cdir, ctp = RUNS / ctrl, EVAL / ctrl / "test_predictions.csv"
    if not (cdir / "summary.json").exists() or not ctp.exists():
        print(f"skip control figure: {ctrl} needs a finished run and r3 test predictions "
              f"(python scripts/r3_evaluate_reduced.py --runs {ctrl} --no-risk)")
    else:
        cs = json.loads((cdir / "summary.json").read_text())
        ch = pd.read_csv(cdir / "history.csv")
        ct = pd.read_csv(ctp)
        C = C_DEEPSETS_ALL
        fig, axs = plt.subplots(1, 3, figsize=(PAGE_W, 2.35), layout="constrained")
        ax = axs[0]                                                   # (a) training
        ax.plot(ch.epoch, ch.val_mae_ens_kwh, color=C, lw=0.8)
        ax.plot(cs["best_epoch"], ch.val_mae_ens_kwh.iloc[cs["best_epoch"] - 1], "o", color=C, ms=2.5)
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation ENS MAE (kWh)")
        ax.set_title("(a)", loc="left", fontsize=8)
        ax = axs[1]                                                   # (b) predicted vs true, test
        lo, hi = 3, 3e4
        xx = np.logspace(np.log10(lo), np.log10(hi), 50)
        ax.fill_between(xx, xx * 0.8, xx * 1.2, color="0.9", lw=0)
        ax.plot(xx, xx, color="0.4", lw=0.6)
        zero = ct.ens_kwh_true < 1
        ax.scatter(ct.ens_kwh_true[~zero], ct.ens_kwh_pred[~zero], s=2.5, c=C, linewidths=0, alpha=0.8)
        ax.scatter(np.full(zero.sum(), lo * 1.15), np.clip(ct.ens_kwh_pred[zero], lo * 1.15, None), marker="x",
                   s=12, c="0.3", linewidths=0.7, clip_on=False)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("True ENS (kWh)")
        ax.set_ylabel("Predicted ENS (kWh)")
        ax.set_title("(b)", loc="left", fontsize=8)
        ax = axs[2]                                                   # (c) test error by k
        kb = pd.cut(ct.k, [KB[0][0] - 0.5] + [hi_ + 0.5 for _, hi_ in KB], labels=K_ORDER).astype(str)
        rr = (ct.ens_kwh_pred - ct.ens_kwh_true).abs() / np.maximum(ct.ens_kwh_true, FLOOR) * 100
        xs = np.arange(len(K_ORDER))
        ax.plot(xs, rr.groupby(kb).median().reindex(K_ORDER), color=C, marker="o", ms=3.5)
        ax.plot(xs, (rr > 20).groupby(kb).mean().reindex(K_ORDER) * 100, color=C, ls=(0, (4, 2)), marker="s",
                ms=3.5, mfc="white")
        ax.set_xticks(xs, [k.replace("-", "–") for k in K_ORDER])
        ax.set_xlabel("Failed poles per scenario, $k$")
        ax.set_ylabel("Test error (%)")
        ax.set_ylim(0, None)
        ax.set_title("(c)", loc="left", fontsize=8)
        fig.legend([Line2D([], [], color=C, lw=0.8), Line2D([], [], ls="none", marker="o", color=C, ms=2.5),
                    Line2D([], [], color=C, marker="o", ms=3.5),
                    Line2D([], [], color=C, ls=(0, (4, 2)), marker="s", ms=3.5, mfc="white")],
                   ["DeepSets (no edges), all flags visible", "Best epoch (weights kept)", "Median relative error",
                    "Samples off by > 20%"], loc="outside lower center", ncol=4, frameon=False)
        save(fig, "fig_reduced_control")
        met_c = pd.read_csv(EVAL / "metrics.csv")
        g = met_c[met_c.run == ctrl].set_index("split").reindex(["train", "val", "test"]).dropna(how="all")
        ctab = pd.DataFrame({"Split": g.index, "Loss": g.loss.map("{:.4f}".format),
                             "ENS MAE": g.mae_kwh.map("{:,.1f}".format), "ENS RMSE": g.rmse_kwh.map("{:,.1f}".format),
                             "Bias": g.bias_kwh.map("{:+,.1f}".format), "R2": g.r2.map("{:.4f}".format),
                             "Median rel": g.median_rel_err_pct.map("{:.1f}".format),
                             "Within 20": g.within_20pct.map("{:.0f}".format),
                             "PV MAE": g.pv_mae_kwh.map("{:.1f}".format)})
        ctab.to_csv(TAB / "tab_reduced_control.csv", index=False)
        print(f"fig_reduced_control and tab_reduced_control from {ctrl} (best epoch {cs['best_epoch']})")
        print(ctab.to_string(index=False))