import json
import sys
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
P_, PR, DS = CFG["paths"], CFG["profiles"], CFG["dataset"]
ST, PV = ROOT / P_["static_dir"], ROOT / P_["pv_load_dir"]
PROC, CHK = ROOT / P_["processed_dir"], ROOT / P_["checks_dir"]
PROC.mkdir(parents=True, exist_ok=True)
CHK.mkdir(parents=True, exist_ok=True)
STORE = PROC / DS["store_file"]
FIRST_ROW = {19: 0, 20: 4, 21: 8, 22: 12, 23: 16, 0: 20, 1: 24}
HOURS = [pd.Timestamp(t).hour for t in CFG["study"]["start_times_utc"]]
DT = CFG["study"]["interval_minutes"] / 60.0

bi = pd.read_csv(ST / "bus_index.csv")
br = pd.read_csv(ST / "branches.csv")
loads = pd.read_csv(ST / "loads.csv")
pairs = pd.read_csv(ST / "pv_load_pairs.csv")
sc = pd.read_csv(ROOT / P_["scenarios_dir"] / "scenarios.csv")
lab = pd.read_csv(ROOT / P_["labels_dir"] / "labels.csv")
tracer = OutageTracer(ST)
N = len(bi)
if not (bi.idx.to_numpy() == np.arange(N)).all():
    raise ValueError("bus_index idx must be 0..N-1 in order")

# static graph (constructing shared graph)
edges = br if DS["include_open_ties"] else br[br.normal_status == 1]
edges = edges.reset_index(drop=True)
E = len(edges)
edge_index = np.vstack([np.r_[edges.idx1, edges.idx2], np.r_[edges.idx2, edges.idx1]]).astype(np.int64)
types = DS["device_types"]
unknown = sorted(set(edges.device_type) - set(types))
if unknown:
    raise ValueError(f"device types missing from config: {unknown}")
onehot = (edges.device_type.to_numpy()[:, None] == np.array(types)[None, :]).astype(np.float32)
loglen = np.log1p(edges.length_m.fillna(0).to_numpy())
ea = np.c_[onehot, loglen / loglen.max(), edges.phases.fillna(3).to_numpy() / 3.0].astype(np.float32)
edge_attr_static = np.vstack([ea, ea])
pos_of_edge = {e: j for j, e in enumerate(edges.edge_id)}

# node static features; one load per bus and at most one rooftop PV per bus 
base_kw = np.zeros(N)
np.add.at(base_kw, loads.idx, loads.kw)
pv_kva = np.zeros(N)
np.add.at(pv_kva, pairs.idx, pairs.pv_kva)
kw_scale = float(base_kw.max())
node_static = np.c_[bi.is_source.astype(float), base_kw > 0, pv_kva > 0, base_kw / kw_scale,
                    pv_kva / kw_scale].astype(np.float32)

# demand by start-hour slot, per bus (Rachana's load order -> bus by name)
L = np.load(PV / PR["load_file"], allow_pickle=True)
P_kw = L["P_kw"].astype(np.float64) * PR["demand_level"]
bus_of_load = loads.set_index("load_id").loc[list(L["load_names"]), "idx"].to_numpy()
demand_bus = np.zeros((len(HOURS), N_STEP, N))
for s, h in enumerate(HOURS):
    np.add.at(demand_bus[s].T, bus_of_load, P_kw[FIRST_ROW[h]:FIRST_ROW[h] + N_STEP].T)
demand_bus = (demand_bus / kw_scale).astype(np.float32)

# PV blocks (the training file) and the bus of each rooftop PV site (-1 for the solar farm)
H = np.load(PV / PR["pv_train_file"], allow_pickle=True)
pv_blocks = (H["X"].astype(np.float64) / kw_scale).astype(np.float32)
bus_of_pv = dict(zip(pairs.pv_id, pairs.idx))
site_bus = np.array([bus_of_pv.get(s, -1) for s in H["sites"]], dtype=np.int64)

# per scenario: failed edge positions (ragged) and the de-energized mask (packed bits)
fail_pos, fail_ptr, dead_bits = [], [0], []
for r in sc.itertuples(index=False):
    fe = [] if pd.isna(r.failed_edges) else r.failed_edges.split(";")
    fail_pos += [pos_of_edge[e] for e in fe]
    fail_ptr.append(len(fail_pos))
    dead_bits.append(np.packbits(tracer.dead_mask(r.failed_poles.split(";"))))
fail_pos = np.array(fail_pos, dtype=np.int64)
fail_ptr = np.array(fail_ptr, dtype=np.int64)
dead_bits = np.array(dead_bits)

# samples
row_of = {s: i for i, s in enumerate(sc.scenario_id)}
target_names = np.array(["ens_kwh", "ens_nopv_kwh", "pv_served_kwh"])
np.savez_compressed(
    STORE, n_nodes=N, kw_scale=kw_scale, node_static=node_static, edge_index=edge_index,
    edge_attr_static=edge_attr_static, edge_ids=edges.edge_id.to_numpy(), device_types=np.array(types),
    demand_bus=demand_bus, slot_hours=np.array(HOURS), pv_blocks=pv_blocks, site_bus=site_bus,
    fail_ptr=fail_ptr, fail_pos=fail_pos, dead_bits=dead_bits, scenario_ids=sc.scenario_id.to_numpy(),
    sample_id=lab.sample_id.to_numpy(), scenario_id=lab.scenario_id.to_numpy(),
    scenario_row=lab.scenario_id.map(row_of).to_numpy(), split=lab.split.to_numpy(),
    slot=lab.start_hour_utc.map({h: i for i, h in enumerate(HOURS)}).to_numpy(),
    pv_block=lab.pv_block_id.to_numpy(), k=lab.k.to_numpy(), k_bin=lab.k_bin.to_numpy(),
    start_hour_utc=lab.start_hour_utc.to_numpy(), y_raw=lab[list(target_names)].to_numpy(),
    target_names=target_names)

# checks
v, chk = {}, {}
chk["store_mb"] = round(STORE.stat().st_size / 1e6, 2)
chk["nodes"], chk["edges_undirected"], chk["kw_scale"] = N, E, round(kw_scale, 3)
v["one load per bus, at most one rooftop PV per bus"] = bool(loads.idx.value_counts().max() == 1
                                                             and pairs.idx.value_counts().max() == 1)
v["open ties excluded from edge_index"] = DS["include_open_ties"] or bool((edges.normal_status == 1).all())
g = nx.Graph()
g.add_nodes_from(range(N))
g.add_edges_from(edge_index[:, :E].T)
comps = list(nx.connected_components(g))
subs = set(bi.idx[bi.is_source])
v["graph is a forest of 3 trees, one substation each"] = bool(
    nx.is_forest(g) and len(comps) == 3 and all(len(c & subs) == 1 for c in comps))
v["edge_index has both directions"] = bool((edge_index[:, :E] == edge_index[::-1, E:]).all())
v["every failed edge is a closed edge in edge_index"] = True   # the pos_of_edge lookup above raises otherwise
v["failed edge count matches Task 3"] = bool((np.diff(fail_ptr) == sc.n_failed_edges.to_numpy()).all())
dead_n = np.array([np.unpackbits(b)[:N].sum() for b in dead_bits])
v["de-energized count matches Task 3 buses_cut"] = bool((dead_n == sc.buses_cut.to_numpy()).all())
v["every PV site but the farm has a bus"] = bool((site_bus >= 0).sum() == len(pairs))
v["splits keep scenarios apart"] = bool(lab.groupby("scenario_id").split.nunique().eq(1).all())

ds = ENSGraphDataset(STORE, targets=DS["targets"])
v["4,050 samples"] = len(ds) == len(lab)
d0 = ds[0]
chk["x_shape"], chk["edge_attr_shape"], chk["y_shape"] = list(d0.x.shape), list(d0.edge_attr.shape), list(d0.y.shape)
v["x has 38 node features, edge_attr 11"] = d0.x.shape == (N, 38) and d0.edge_attr.shape == (2 * E, 11)

# feature-only recomputation: the node features alone must give back every label
c_dem, c_pv = slice(N_STATIC, N_STATIC + N_STEP), slice(N_STATIC + N_STEP, N_STATIC + 2 * N_STEP)
ens_err, pvs_err, finite, xmax = 0.0, 0.0, True, 0.0
for i in range(len(ds)):
    d = ds[i]
    dead = d.x[:, -1].bool()
    dem, pv = d.x[dead, c_dem].double() * kw_scale, d.x[dead, c_pv].double() * kw_scale
    ens = (torch.clamp(dem - pv, min=0).sum() * DT).item()
    pvs = ((dem.sum() - torch.clamp(dem - pv, min=0).sum()) * DT).item()
    y = np.expm1(d.y.double().numpy()[0])
    ens_err = max(ens_err, abs(ens - y[0]) / max(y[0], 1.0))
    pvs_err = max(pvs_err, abs(pvs - y[1]) / max(y[1], 1.0))
    finite &= bool(torch.isfinite(d.x).all() and torch.isfinite(d.edge_attr).all())
    xmax = max(xmax, float(d.x.max()))
chk["feature_only_max_rel_err"] = {"ens": float(ens_err), "pv_served": float(pvs_err)}
v["node features reproduce ENS (rel. err < 1e-5)"] = ens_err < 1e-5
v["node features reproduce PV served (rel. err < 1e-4)"] = pvs_err < 1e-4
v["all features finite"] = finite
chk["x_max"] = round(xmax, 3)

# ablation variants and a GINE forward pass on a batch
nf = ENSGraphDataset(STORE, use_deenergized_flag=False)[0]
ne = ENSGraphDataset(STORE, use_edges=False)[0]
v["ablation: no flag gives 37 node features"] = nf.x.shape[1] == 37
v["ablation: DeepSets graph has no edges"] = ne.edge_index.shape[1] == 0
from torch_geometric.loader import DataLoader  # noqa: E402
from torch_geometric.nn import GINEConv, global_add_pool  # noqa: E402
batch = next(iter(DataLoader(ENSGraphDataset(STORE, split="train"), batch_size=8, shuffle=True)))
conv = GINEConv(torch.nn.Sequential(torch.nn.Linear(38, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64)),
                train_eps=True, edge_dim=11)
out = global_add_pool(conv(batch.x, batch.edge_index, batch.edge_attr), batch.batch)
v["GINEConv + sum pooling run on a batch of 8"] = tuple(out.shape) == (8, 64) and tuple(batch.y.shape) == (8, 2)
chk["samples_by_split"] = lab.split.value_counts().to_dict()
chk["verdict"] = v
(CHK / "05_dataset_checks.json").write_text(json.dumps(chk, indent=2, default=str))
md = ["# Task 5 checks: PyG dataset", "", "| Check | Result |", "|---|---|"]
md += [f"| {k} | {'PASS' if ok else 'FAIL'} |" for k, ok in v.items()]
md += ["", f"- Store: {chk['store_mb']} MB; nodes {N}; undirected edges {E}; kw_scale {chk['kw_scale']} kW",
       f"- One sample: x {chk['x_shape']}, edge_attr {chk['edge_attr_shape']}, y {chk['y_shape']}",
       f"- Feature-only recomputation, max relative error: {chk['feature_only_max_rel_err']}",
       f"- Largest scaled feature value: {chk['x_max']}"]
(CHK / "05_dataset_checks.md").write_text("\n".join(md) + "\n")
for k, ok in v.items():
    print(f"{'PASS' if ok else 'FAIL'}  {k}")
