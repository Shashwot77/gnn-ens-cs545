"""Reduced-graph experiment, step 1: build the dataset on a graph whose customer chains are merged.

Every load hangs off a chain  L -> X -> SX -> load  (L: primary bus at the tap, X: transformer secondary,
SX: service bus). This script merges each chain into one customer node:
  - SX, X and L are merged when L serves no other customer;
  - when L serves two or more customers (24 L buses), each customer's SX and X are merged and L stays a bus.
The internal edges (transformer L-X, service line X-SX) disappear; every other edge keeps its features.
Merged customer nodes get no de-energized flag (it is hidden), so a GINE model must learn from the flags of the
buses around them, or from the failed edges, whether a customer is cut off.

The samples are the same as in Tasks 3-4 (same scenarios, PV blocks and ENS labels: ENS depends on the physical
system, not on how we draw the graph). The output store has the same layout as data/processed/dataset_store.npz,
so src/dataset.py (ENSGraphDataset) reads it unchanged; it also carries the flag mask (flag_keep).

Inputs : data/static (Task 1-2), data/scenarios/scenarios.csv, data/labels/labels.csv, data/raw/pv_load
Outputs: data/processed_reduced/reduced_store.npz, data/processed_reduced/reduced_nodes.csv (bus -> node),
         results/reduced/checks.md and .json

Run from the repository root:  python scripts/r1_build_reduced_dataset.py
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import N_STATIC, N_STEP, ENSGraphDataset  # noqa: E402
from src.outage import OutageTracer  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
P_, PR, DS, RD = CFG["paths"], CFG["profiles"], CFG["dataset"], CFG["reduced"]
ST, PV = ROOT / P_["static_dir"], ROOT / P_["pv_load_dir"]
STORE = ROOT / RD["store_file"]
OUT = ROOT / Path(RD["runs_dir"]).parent        # results/reduced
STORE.parent.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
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
_ap = argparse.ArgumentParser()
_ap.add_argument("--overwrite", action="store_true", help="rebuild even if the reduced store already exists")
if STORE.exists() and not _ap.parse_args().overwrite:
    raise SystemExit(f"{STORE} already exists; nothing was changed. Use --overwrite to rebuild it.")

FIRST_ROW = {19: 0, 20: 4, 21: 8, 22: 12, 23: 16, 0: 20, 1: 24}
HOURS = [pd.Timestamp(t).hour for t in CFG["study"]["start_times_utc"]]
DT = CFG["study"]["interval_minutes"] / 60.0
KB = CFG["outages"]["k_bins"]

bi = pd.read_csv(ST / "bus_index.csv")
br = pd.read_csv(ST / "branches.csv")
loads = pd.read_csv(ST / "loads.csv")
pairs = pd.read_csv(ST / "pv_load_pairs.csv")
sc = pd.read_csv(ROOT / P_["scenarios_dir"] / "scenarios.csv")
lab = pd.read_csv(ROOT / P_["labels_dir"] / "labels.csv")
tracer = OutageTracer(ST)
N0 = len(bi)
bus = bi.bus.to_numpy()
idx_of = dict(zip(bi.bus, bi.idx))
parent = dict(zip(bi.bus, bi.parent_bus))

# ------------------------------------------------------------------ 1. groups of original buses
sx_list = list(bi.bus[bi.has_load])
x_of = {s: parent[s] for s in sx_list}
l_of = {s: parent[x_of[s]] for s in sx_list}
cust_per_l = Counter(l_of.values())
merge_l = "l" in RD["merge"]
group_of = np.arange(N0)                      # representative original index of each bus's group
members = defaultdict(list)
for s in sx_list:
    top = l_of[s] if (merge_l and cust_per_l[l_of[s]] == 1) else x_of[s]
    for b in ([s, x_of[s], top] if top == l_of[s] else [s, x_of[s]]):
        group_of[idx_of[b]] = idx_of[top]
for i in range(N0):
    members[group_of[i]].append(i)
reps = np.array(sorted(members))              # one reduced node per representative, in original index order
new_of_rep = {r: j for j, r in enumerate(reps)}
new_of = np.array([new_of_rep[group_of[i]] for i in range(N0)])   # original bus -> reduced node
N = len(reps)
merged = np.array([len(members[r]) > 1 for r in reps])

# ------------------------------------------------------------------ 2. reduced edges
closed = br[br.normal_status == 1].reset_index(drop=True)
u, v = new_of[closed.idx1.to_numpy()], new_of[closed.idx2.to_numpy()]
keep_e = u != v
internal_edges = set(closed.edge_id[~keep_e])
edges = closed[keep_e].reset_index(drop=True)
eu, ev = u[keep_e], v[keep_e]
E = len(edges)
edge_index = np.vstack([np.r_[eu, ev], np.r_[ev, eu]]).astype(np.int64)
types = DS["device_types"]
onehot = (edges.device_type.to_numpy()[:, None] == np.array(types)[None, :]).astype(np.float32)
loglen = np.log1p(edges.length_m.fillna(0).to_numpy())
ea = np.c_[onehot, loglen / loglen.max(), edges.phases.fillna(3).to_numpy() / 3.0].astype(np.float32)
edge_attr_static = np.vstack([ea, ea])
pos_of_edge = {e: j for j, e in enumerate(edges.edge_id)}

# ------------------------------------------------------------------ 3. node features (same 38-column layout)
base_kw = np.zeros(N)
np.add.at(base_kw, new_of[loads.idx.to_numpy()], loads.kw.to_numpy())
pv_kva = np.zeros(N)
np.add.at(pv_kva, new_of[pairs.idx.to_numpy()], pairs.pv_kva.to_numpy())
is_sub = np.zeros(N)
is_sub[new_of[bi.idx[bi.is_source].to_numpy()]] = 1
kw_scale = float(base_kw.max())
node_static = np.c_[is_sub, base_kw > 0, pv_kva > 0, base_kw / kw_scale, pv_kva / kw_scale].astype(np.float32)

L = np.load(PV / PR["load_file"], allow_pickle=True)
P_kw = L["P_kw"].astype(np.float64) * PR["demand_level"]
node_of_load = new_of[loads.set_index("load_id").loc[list(L["load_names"]), "idx"].to_numpy()]
demand_bus = np.zeros((len(HOURS), N_STEP, N))
for s_, h in enumerate(HOURS):
    np.add.at(demand_bus[s_].T, node_of_load, P_kw[FIRST_ROW[h]:FIRST_ROW[h] + N_STEP].T)
demand_bus = (demand_bus / kw_scale).astype(np.float32)

H = np.load(PV / PR["pv_train_file"], allow_pickle=True)
pv_blocks = (H["X"].astype(np.float64) / kw_scale).astype(np.float32)
bus_of_pv = dict(zip(pairs.pv_id, pairs.idx))
site_bus = np.array([new_of[bus_of_pv[s_]] if s_ in bus_of_pv else -1 for s_ in H["sites"]], dtype=np.int64)

# flag mask: hidden on merged customer nodes
flag_keep = np.ones(N, np.float32)
if RD["hide_flag_on_merged"]:
    flag_keep[merged] = 0.0

# ------------------------------------------------------------------ 4. per scenario: failed edges, de-energized nodes
fail_pos, fail_ptr, dead_bits, internal_hits, mixed = [], [0], [], 0, 0
for r in sc.itertuples(index=False):
    fe = [] if pd.isna(r.failed_edges) else r.failed_edges.split(";")
    internal_hits += sum(e in internal_edges for e in fe)
    fail_pos += [pos_of_edge[e] for e in fe if e in pos_of_edge]
    fail_ptr.append(len(fail_pos))
    d0 = tracer.dead_mask(r.failed_poles.split(";"))
    dn = np.zeros(N, bool)
    np.logical_or.at(dn, new_of, d0)
    alive_any = np.zeros(N, bool)
    np.logical_or.at(alive_any, new_of, ~d0)
    mixed += int((dn & alive_any).sum())     # a group partly cut off would break the merge
    dead_bits.append(np.packbits(dn))
fail_pos, fail_ptr, dead_bits = np.array(fail_pos, np.int64), np.array(fail_ptr, np.int64), np.array(dead_bits)

# ------------------------------------------------------------------ 5. samples (same as Task 4) and save
row_of = {s_: i for i, s_ in enumerate(sc.scenario_id)}
lab["k_bin"] = pd.cut(lab.k, [KB[0][0] - 0.5] + [hi + 0.5 for _, hi in KB],
                      labels=[f"{lo}-{hi}" for lo, hi in KB]).astype(str)
target_names = np.array(["ens_kwh", "ens_nopv_kwh", "pv_served_kwh"])
np.savez_compressed(
    STORE, n_nodes=N, kw_scale=kw_scale, node_static=node_static, edge_index=edge_index,
    edge_attr_static=edge_attr_static, edge_ids=edges.edge_id.to_numpy(), device_types=np.array(types),
    demand_bus=demand_bus, slot_hours=np.array(HOURS), pv_blocks=pv_blocks, site_bus=site_bus,
    fail_ptr=fail_ptr, fail_pos=fail_pos, dead_bits=dead_bits, flag_keep=flag_keep, merged=merged,
    scenario_ids=sc.scenario_id.to_numpy(), sample_id=lab.sample_id.to_numpy(),
    scenario_id=lab.scenario_id.to_numpy(), scenario_row=lab.scenario_id.map(row_of).to_numpy(),
    split=lab.split.to_numpy(), slot=lab.start_hour_utc.map({h: i for i, h in enumerate(HOURS)}).to_numpy(),
    pv_block=lab.pv_block_id.to_numpy(), k=lab.k.to_numpy(), k_bin=lab.k_bin.to_numpy(),
    start_hour_utc=lab.start_hour_utc.to_numpy(), y_raw=lab[list(target_names)].to_numpy(),
    target_names=target_names)
pd.DataFrame({"bus_idx": np.arange(N0), "bus": bus, "node": new_of, "node_is_merged": merged[new_of]}) \
  .to_csv(STORE.parent / "reduced_nodes.csv", index=False)

# ------------------------------------------------------------------ 6. checks
v_, chk = {}, {}
chk.update(original_nodes=N0, reduced_nodes=N, merged_customer_nodes=int(merged.sum()),
           customers_with_l_merged=int(sum(cust_per_l[l_of[s_]] == 1 for s_ in sx_list)) if merge_l else 0,
           l_buses_shared_by_customers=int(sum(c > 1 for c in cust_per_l.values())),
           original_edges=len(closed), reduced_edges=E, removed_internal_edges=len(internal_edges),
           kw_scale=round(kw_scale, 3), store_mb=round(STORE.stat().st_size / 1e6, 2))
g = nx.Graph()
g.add_nodes_from(range(N))
g.add_edges_from(edge_index[:, :E].T)
comps = list(nx.connected_components(g))
subs = set(np.flatnonzero(is_sub))
v_["reduced graph is a forest of 3 trees, one substation each"] = bool(
    nx.is_forest(g) and len(comps) == 3 and all(len(c & subs) == 1 for c in comps))
v_["no parallel edges after merging"] = len({tuple(sorted(p)) for p in zip(eu, ev)}) == E
v_["every load in exactly one merged node"] = bool((node_static[:, 1] == merged).all() and
                                                   np.bincount(node_of_load, minlength=N).max() == 1)
v_["at most one rooftop PV per node"] = bool(np.bincount(site_bus[site_bus >= 0], minlength=N).max() == 1)
v_["no failed edge is internal to a merged node"] = internal_hits == 0
v_["merged nodes are never partly cut off"] = mixed == 0
v_["failed edge count matches Task 3"] = bool((np.diff(fail_ptr) == sc.n_failed_edges.to_numpy()).all())
v_["flag hidden exactly on merged nodes"] = bool(((flag_keep == 0) == merged).all()) if RD["hide_flag_on_merged"] else True

ds = ENSGraphDataset(STORE, targets=DS["targets"])
d0 = ds[0]
chk["x_shape"], chk["edge_attr_shape"] = list(d0.x.shape), list(d0.edge_attr.shape)
v_["4,050 samples, 38 node and 11 edge features"] = len(ds) == len(lab) and d0.x.shape[1] == 38 \
    and d0.edge_attr.shape[1] == 11
v_["flag column is zero on merged nodes"] = bool((d0.x[torch.from_numpy(merged), -1] == 0).all())
# the node features plus the true cut-off mask must give back every label
c_dem, c_pv = slice(N_STATIC, N_STATIC + N_STEP), slice(N_STATIC + N_STEP, N_STATIC + 2 * N_STEP)
err = 0.0
for i in range(len(ds)):
    d = ds[i]
    dead = torch.from_numpy(ds.dead_mask(int(ds.s["scenario_row"][i])))
    dem, pv = d.x[dead, c_dem].double() * kw_scale, d.x[dead, c_pv].double() * kw_scale
    ens = (torch.clamp(dem - pv, min=0).sum() * DT).item()
    y = float(np.expm1(d.y.double().numpy()[0, 0]))
    err = max(err, abs(ens - y) / max(y, 1.0))
chk["feature_only_max_rel_err"] = float(err)
v_["node features + cut-off mask reproduce every ENS label"] = err < 1e-5

# receptive field: hops from each cut-off customer node to the nearest visible signal
# (a de-energized bus whose flag is shown: the signal sits on that bus; a failed edge: seen one hop past its child)
par_new = np.full(N, -1)
for j, r in enumerate(reps):
    top = bus[r]
    p = parent.get(top)
    par_new[j] = new_of[idx_of[p]] if isinstance(p, str) else -1
child_of_pos = {}
for j in range(E):
    a, b = eu[j], ev[j]
    child_of_pos[j] = b if par_new[b] == a else a
need = []
for r_i, r in enumerate(sc[sc.split == "train"].itertuples(index=False)):
    ri = row_of[r.scenario_id]
    dn = np.unpackbits(dead_bits[ri])[:N].astype(bool)
    fchild = {child_of_pos[p] for p in fail_pos[fail_ptr[ri]:fail_ptr[ri + 1]]}
    for c in np.flatnonzero(dn & merged):
        hops, node, found = 0, c, None
        while node >= 0 and found is None:
            if node != c and dn[node] and flag_keep[node] == 1:
                found = hops
            elif node in fchild:
                found = hops + 1
            node, hops = par_new[node], hops + 1
        need.append(found if found is not None else 999)
need = np.array(need)
layers = RD["experiments"][next(iter(RD["experiments"]))]["num_layers"]
chk["receptive_field"] = {"cut_off_customer_nodes_train": int(len(need)), "layers": layers,
                          "share_out_of_reach_pct": round(float((need > layers).mean() * 100), 2),
                          "median_layers_needed": int(np.median(need)),
                          "share_within_1_2_3_4_hops_pct": [round(float((need <= h).mean() * 100), 1)
                                                            for h in (1, 2, 3, 4)]}
chk["verdict"] = v_
(OUT / "checks.json").write_text(json.dumps(chk, indent=2, default=str))
md = ["# Reduced graph: dataset checks", "", "| Check | Result |", "|---|---|"]
md += [f"| {k} | {'PASS' if ok else 'FAIL'} |" for k, ok in v_.items()]
md += [""] + [f"- {k}: {chk[k]}" for k in chk if k != "verdict"]
(OUT / "checks.md").write_text("\n".join(md) + "\n")
for k, ok in v_.items():
    print(f"{'PASS' if ok else 'FAIL'}  {k}")
print(f"{N0} buses -> {N} nodes ({int(merged.sum())} merged customer nodes); {len(closed)} -> {E} edges")
print(f"receptive field with {layers} layers: {chk['receptive_field']}")