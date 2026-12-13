"""Figures and table for Task 5: the IEEE 9500 system as the GINE graph. Vector output at final IEEE size.

  fig_ml_graph          (a) edges by device type, (b) nodes by role
  fig_graph_sample      one training sample as the model sees it: failed edges and de-energized nodes,
                        demand and available PV at the first step
  fig_receptive_field   how many GINE layers a cut-off bus needs to see a failed edge
  tab_graph_stats       graph statistics per feeder

Run from the repository root after scripts/05_build_dataset.py:  python scripts/plot_05_graph.py
"""
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.ticker import FixedLocator, ScalarFormatter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import N_STATIC, N_STEP, ENSGraphDataset  # noqa: E402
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
# Same meanings as earlier figures: orange = PV, gray = background, red = failed, blue = New Neighborhood,
# viridis = load. Device types use colors not used for anything else.
C_PV, C_FAIL, C_NN, C_SUB = "#d95f02", "#d62728", "#1f4e9c", "black"
DEV = {"overhead_line": ("Overhead line", "0.25", 0.35), "underground_line": ("Underground line", "#7b3294", 0.9),
       "service_line": ("Service line", "0.65", 0.35), "transformer": ("Transformer", "#1b7837", 0.9)}

CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
P_ = CFG["paths"]
ST, FIG, TAB = ROOT / P_["static_dir"], ROOT / P_["figures_dir"], ROOT / P_["tables_dir"]
STORE = ROOT / P_["processed_dir"] / CFG["dataset"]["store_file"]

bi = pd.read_csv(ST / "bus_index.csv")
br = pd.read_csv(ST / "branches.csv")
sc = pd.read_csv(ROOT / P_["scenarios_dir"] / "scenarios.csv")
lab = pd.read_csv(ROOT / P_["labels_dir"] / "labels.csv")
tracer = OutageTracer(ST)
N = len(bi)

lat0, lon0 = bi.latitude.mean(), bi.longitude.mean()
kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57
bx, by = ((bi.longitude - lon0) * kx).values, ((bi.latitude - lat0) * ky).values


def segs(df):
    return np.stack([np.c_[bx[df.idx1], by[df.idx1]], np.c_[bx[df.idx2], by[df.idx2]]], axis=1)


def grid(n, ratio, bottom, top=0.25, left=0.45, right=0.08, gap=0.12):
    """Fixed layout: n map panels of equal size (width:height = ratio) in one row, with room below for labels,
    legends and colorbars. Returns the figure, the axes and the panel size in inches."""
    w = (PAGE_W - left - right - (n - 1) * gap) / n
    h = w / ratio
    H = bottom + h + top
    fig = plt.figure(figsize=(PAGE_W, H))
    axs = [fig.add_axes([(left + j * (w + gap)) / PAGE_W, bottom / H, w / PAGE_W, h / H]) for j in range(n)]
    return fig, axs, (w, h, H, left, gap)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.svg")
    plt.close(fig)


closed = br[br.normal_status == 1]
ties = br[br.normal_status == 0]
src = bi[bi.is_source]
nn_file = ROOT / P_["raw_dir"] / "nn/new_neighborhood_audit.csv"
hull = None
if nn_file.exists():
    idx_of = dict(zip(bi.bus, bi.idx))
    nn_idx = np.array([idx_of[b] for b in pd.read_csv(nn_file).bus])
    pts = np.c_[bx[nn_idx], by[nn_idx]]
    hull = pts[ConvexHull(pts).vertices]
    hull = hull.mean(0) + (hull - hull.mean(0)) * 1.12

# =================================================================== Fig. 1: the ML graph
XL = (bx.min() - 0.4, bx.max() + 0.4)
YL = (by.min() - 0.4, by.max() + 0.4)
fig, axs, _ = grid(2, (XL[1] - XL[0]) / (YL[1] - YL[0]), bottom=1.2, gap=0.3)
ax = axs[0]
handles, labels = [], []
for t, (name, c, lw) in DEV.items():
    d = closed[closed.device_type == t]
    ax.add_collection(LineCollection(segs(d), colors=c, linewidths=lw, zorder=2 if t == "underground_line" else 1))
    handles.append(Line2D([], [], color=c, lw=1.2))
    labels.append(f"{name} ({len(d):,})")
for t, m, ms in [("switch", "s", 3), ("regulator", "D", 5)]:
    d = closed[closed.device_type == t]
    ax.scatter((bx[d.idx1] + bx[d.idx2]) / 2, (by[d.idx1] + by[d.idx2]) / 2, marker=m, s=ms, c="black",
               linewidths=0, zorder=3)
    handles.append(Line2D([], [], ls="none", marker=m, color="black", ms=3 if m == "s" else 3.5))
    labels.append(f"{t.capitalize()} ({len(d):,})")
other = closed[closed.device_type.isin(["device_link", "unknown_line"])]
ax.add_collection(LineCollection(segs(other), colors="black", linewidths=0.8, zorder=2))
handles.append(Line2D([], [], color="black", lw=0.8))
labels.append(f"Other link ({len(other)})")
ax.add_collection(LineCollection(segs(ties), colors="black", linewidths=0.6, linestyles=(0, (2, 1.5)), zorder=2))
handles.append(Line2D([], [], color="black", lw=0.6, ls=(0, (2, 1.5))))
labels.append(f"Open tie, not in graph ({len(ties)})")
ax.set_title("(a) Edges by device type", loc="left", fontsize=8)

ax = axs[1]
ax.add_collection(LineCollection(segs(closed), colors="0.82", linewidths=0.3, zorder=1))
role_none = (~bi.has_load) & (~bi.has_pv) & (~bi.is_source)
role_load = bi.has_load & ~bi.has_pv
ax.scatter(bx[role_none], by[role_none], s=0.3, c="0.6", linewidths=0, zorder=2)
ax.scatter(bx[role_load], by[role_load], s=1.2, c="0.15", linewidths=0, zorder=3)
pvb = bi.has_pv & bi.has_load
ax.scatter(bx[pvb], by[pvb], s=3, c=C_PV, linewidths=0, zorder=4)
if hull is not None:
    ax.add_patch(Polygon(hull, closed=True, fill=False, ec=C_NN, lw=0.8, ls=(0, (3, 1.5)), zorder=5))
h2 = [Line2D([], [], ls="none", marker="o", color="0.6", ms=1.5),
      Line2D([], [], ls="none", marker="o", color="0.15", ms=2),
      Line2D([], [], ls="none", marker="o", color=C_PV, ms=2.5),
      Line2D([], [], color=C_NN, lw=0.8, ls=(0, (3, 1.5)))]
l2 = [f"Bus, no load ({int(role_none.sum()):,})", f"Load bus, no rooftop PV ({int(role_load.sum()):,})",
      f"Rooftop-PV bus ({int(pvb.sum())})", "New Neighborhood"]
ax.set_title("(b) Nodes by role", loc="left", fontsize=8)
for ax in axs:
    ax.scatter(bx[src.idx], by[src.idx], marker="^", s=30, c=C_SUB, linewidths=0, zorder=6)
    for r in src.itertuples():
        off = {"S1": (-11, -3), "S2": (-4, -10), "S3": (5, -3)}[r.feeder]
        ax.annotate(r.feeder, (bx[r.idx], by[r.idx]), xytext=off, textcoords="offset points", fontsize=7,
                    bbox=dict(fc="white", ec="none", pad=0.3), zorder=7)
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.set_xlabel("East (km)")
    ax.tick_params(length=2, pad=1)
axs[0].set_ylabel("North (km)")
h2.append(Line2D([], [], ls="none", marker="^", color=C_SUB, ms=5))
l2.append("Substation (3)")
axs[0].legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False,
              handlelength=1.4, columnspacing=1.0)
axs[1].legend(h2, l2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False,
              handlelength=1.4, columnspacing=1.0)
save(fig, "fig_ml_graph")

# =================================================================== Fig. 2: one sample as the model sees it
ds = ENSGraphDataset(STORE)
cand = lab[(lab.split == "train") & (lab.start_hour_utc == 19) & lab.pv_homes_cut.between(5, 20)
           & lab.customers_cut.between(30, 200) & (lab.k <= 3)]


def extent(sid):
    m = tracer.dead_mask(sc.set_index("scenario_id").failed_poles[sid].split(";"))
    return max(np.ptp(bx[m]), np.ptp(by[m]) * 1.3)


cand = cand.assign(ext=[extent(s) for s in cand.scenario_id]).sort_values(["ext", "pv_served_kwh"],
                                                                          ascending=[True, False])
row = cand.iloc[0]
i = int(np.flatnonzero(ds.s["sample_id"] == row.sample_id)[0])
d = ds[i]
x = d.x.numpy()
dead = x[:, -1].astype(bool)
dem = x[:, N_STATIC] * ds.kw_scale
pv = x[:, N_STATIC + N_STEP] * ds.kw_scale
ne = d.edge_index.shape[1] // 2
ei = d.edge_index.numpy()[:, :ne]
failed = d.edge_attr.numpy()[:ne, -1].astype(bool)
seg_e = np.stack([np.c_[bx[ei[0]], by[ei[0]]], np.c_[bx[ei[1]], by[ei[1]]]], axis=1)
dead_e = dead[ei[0]] & dead[ei[1]]

x0, x1 = bx[dead].min(), bx[dead].max()
y0, y1 = by[dead].min(), by[dead].max()
half = max(x1 - x0, (y1 - y0) * 1.25, 0.6) / 2 * 1.35
cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
Z = (cx - half, cx + half, cy - half / 1.25, cy + half / 1.25)
inz = (bx > Z[0]) & (bx < Z[1]) & (by > Z[2]) & (by < Z[3])

fig, axs, (w, h, H, left, gap) = grid(3, 1.25, bottom=1.0)
for ax in axs:
    ax.add_collection(LineCollection(seg_e[~failed], colors="0.75", linewidths=0.5, zorder=1))
    ax.set_xlim(Z[0], Z[1])
    ax.set_ylim(Z[2], Z[3])
    ax.set_xlabel("East (km)")
    ax.tick_params(length=2, pad=1)
axs[0].set_ylabel("North (km)")
for ax in axs[1:]:
    ax.tick_params(labelleft=False)


def cbar(j, mappable, label):
    cax = fig.add_axes([(left + j * (w + gap) + 0.1 * w) / PAGE_W, 0.36 / H, 0.8 * w / PAGE_W, 0.07 / H])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.set_label(label)
    cb.ax.tick_params(labelsize=7, length=2)


ax = axs[0]
ax.add_collection(LineCollection(seg_e[failed], colors=C_FAIL, linewidths=2.2, zorder=3))
ax.scatter(bx[inz & ~dead], by[inz & ~dead], s=2, c="0.15", linewidths=0, zorder=2)
ax.scatter(bx[inz & dead], by[inz & dead], s=7, facecolors="white", edgecolors="0.35", linewidths=0.5, zorder=2)
ax.set_title("(a) Failed edges, de-energized nodes", loc="left", fontsize=8)
ax.legend([Line2D([], [], color=C_FAIL, lw=2.2), Line2D([], [], ls="none", marker="o", color="0.15", ms=2),
           Line2D([], [], ls="none", marker="o", mfc="white", mec="0.35", ms=3.5)],
          ["Failed = 1", "De-energized = 0", "De-energized = 1"], loc="upper center",
          bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False, handlelength=1.4, columnspacing=1.0)

ax = axs[1]
m = inz & (dem > 0)
sc1 = ax.scatter(bx[m], by[m], s=9, c=dem[m], cmap="viridis", vmin=0, vmax=np.ceil(dem[m].max()),
                 linewidths=0, zorder=3)
ax.set_title("(b) Demand, first step", loc="left", fontsize=8)
cbar(1, sc1, "Demand (kW)")

ax = axs[2]
m = inz & (pv > 0)
ax.scatter(bx[inz & (x[:, 2] == 0) & (dem > 0)], by[inz & (x[:, 2] == 0) & (dem > 0)], s=3, c="0.6",
           linewidths=0, zorder=2)
sc2 = ax.scatter(bx[m], by[m], s=16, c=pv[m], cmap="Oranges", vmin=0, vmax=pv[m].max() * 1.05,
                 marker="s", edgecolors="0.3", linewidths=0.3, zorder=3)
ax.set_title("(c) Available rooftop PV, first step", loc="left", fontsize=8)
cbar(2, sc2, "Available PV (kW); gray: load bus without PV")
save(fig, "fig_graph_sample")
pd.DataFrame([row]).drop(columns="ext").to_csv(FIG / "fig_graph_sample_sample.csv", index=False)

# =================================================================== Fig. 3: receptive field
# For a cut-off bus v, the nearest failed edge above it has child bus c. A GINE layer passes information one hop,
# and c sees the failed edge in layer 1, so v can first see it after depth(v) - depth(c) + 1 layers.
depth = bi.depth.to_numpy()
child_of_edge = dict(zip(closed.edge_id, closed.child_bus.map(dict(zip(bi.bus, bi.idx)))))
need = []
for r in sc[sc.split == "train"].itertuples(index=False):
    if pd.isna(r.failed_edges):
        continue
    cs = sorted({child_of_edge[e] for e in r.failed_edges.split(";")}, key=lambda c: depth[c])
    near = np.full(N, -1)
    for c in cs:                                  # deeper failed edges overwrite shallower ones
        sub = tracer.order[tracer.tin[c]:tracer.tout[c] + 1]
        near[sub] = c
    v = np.flatnonzero(near >= 0)
    need.append(depth[v] - depth[near[v]] + 1)
need = np.concatenate(need)
L = np.arange(1, need.max() + 1)
beyond = np.array([(need > l).mean() * 100 for l in L])
fig, ax = plt.subplots(figsize=(COL_W, 2.3), layout="constrained")
ax.plot(L, beyond, color="black", lw=1.0)
nl = CFG["model"]["num_layers"]
b3 = (need > nl).mean() * 100
ax.axvline(nl, color="0.4", lw=0.6, ls=(0, (2, 2)))
ax.annotate(f"{nl} layers: {b3:.0f}% of cut-off\nbuses cannot see a failed edge", (nl, b3),
            xytext=(6, -78), textcoords="offset points", fontsize=7, va="top",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
ax.plot(nl, b3, "o", color="black", ms=3)
ax.set_xscale("log")
ax.set_xlim(1, L.max())
ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100]))
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_ylim(0, 100)
ax.set_xlabel("GINE layers, $L$")
ax.set_ylabel("Cut-off buses out of reach (%)")
save(fig, "fig_receptive_field")
pd.DataFrame({"layers": L, "pct_cut_off_buses_out_of_reach": beyond.round(3)}).to_csv(
    TAB / "receptive_field_curve.csv", index=False)

# =================================================================== Table: graph statistics per feeder
g = nx.Graph()
g.add_nodes_from(bi.idx)
g.add_edges_from(zip(closed.idx1, closed.idx2))
rows = {}
for f in ["S1", "S2", "S3"]:
    nodes = bi.idx[bi.feeder == f].tolist()
    h = g.subgraph(nodes)
    deg = np.array([dd for _, dd in h.degree()])
    a = max(nx.single_source_shortest_path_length(h, nodes[0]).items(), key=lambda t: t[1])[0]
    diam = max(nx.single_source_shortest_path_length(h, a).values())
    rows[f] = {"Buses": len(nodes), "Edges": h.number_of_edges(), "Mean degree": deg.mean(), "Max degree": deg.max(),
               "Leaf buses (\\%)": 100 * (deg == 1).mean(), "Max depth (hops)": int(bi.depth[bi.feeder == f].max()),
               "Diameter (hops)": diam}
degall = np.array([dd for _, dd in g.degree()])
rows["Total"] = {"Buses": N, "Edges": g.number_of_edges(), "Mean degree": degall.mean(), "Max degree": degall.max(),
                 "Leaf buses (\\%)": 100 * (degall == 1).mean(), "Max depth (hops)": int(bi.depth.max()),
                 "Diameter (hops)": max(rows[f]["Diameter (hops)"] for f in ["S1", "S2", "S3"])}
tab = pd.DataFrame(rows)
tab.to_csv(TAB / "tab_graph_stats.csv")
fmt = {"Buses": "{:,.0f}", "Edges": "{:,.0f}", "Mean degree": "{:.2f}", "Max degree": "{:.0f}",
       "Leaf buses (\\%)": "{:.0f}", "Max depth (hops)": "{:.0f}", "Diameter (hops)": "{:.0f}"}
lines = ["\\begin{table}[!t]", "\\caption{Graph Statistics of the Three Feeders}", "\\label{tab:graph}",
         "\\centering", "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{lrrrr}", "\\toprule",
         "Quantity & S1 & S2 & S3 & Total \\\\", "\\midrule"]
for q in tab.index:
    lines.append(q + " & " + " & ".join(fmt[q].format(tab.loc[q, c]) for c in tab.columns) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
(TAB / "tab_graph_stats.tex").write_text("\n".join(lines) + "\n")
print(tab.round(2).to_string())
print("sample:", row.sample_id, "| out of reach at", nl, "layers:", round(b3, 1), "% | median layers needed:",
      int(np.median(need)))
