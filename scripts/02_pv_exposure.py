'''
for every pole fails, which customers lose their substation connection, and how many of them
have rooftop PV?
--> rooftop PV-to-load pairing table
--> held out poles for testing
--> a pool of poles whose failures affect rooftop-PV customers.
'''

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import yaml

# Reading configuration and input tables

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
ST = ROOT / CFG["paths"]["static_dir"]
CHK = ROOT / CFG["paths"]["checks_dir"]
CHK.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(CFG["project"]["seed"])

bi = pd.read_csv(ST / "bus_index.csv")
br = pd.read_csv(ST / "branches.csv")
loads = pd.read_csv(ST / "loads.csv")
pv = pd.read_csv(ST / "pv_sites.csv")
poles = pd.read_csv(ST / "poles.csv")
pm = pd.read_csv(ST / "pole_component_map.csv")
checks = {}

''' rooftop PV <--> load pairs'''
#========================================================================

roof = pv[pv.pv_id != "pvfarm1"]    # exclude pv_farm (177 rooftop PV selected)
pairs = roof.merge(loads[["load_id", "bus", "kw", "kvar", "numcust"]], on="bus", how="left") # merge on the same bus
pairs = pairs[["pv_order", "pv_id", "load_id", "bus", "idx", "feeder", "kva", "kw", "kvar", "numcust"]]
pairs = pairs.rename(columns={"kva": "pv_kva", "kw": "load_kw", "kvar": "load_kvar"}) # renaming columns
pairs["pv_to_load_ratio"] = (pairs.pv_kva / pairs.load_kw).round(4) # PV_to_load ratio
pairs.to_csv(ST / "pv_load_pairs.csv", index=False)
checks["rooftop_pv_systems"] = len(roof)
checks["rooftop_pv_paired_to_one_load"] = int(pairs.load_id.notna().sum())
checks["max_loads_per_bus"] = int(loads.bus.value_counts().max())
checks["pv_to_load_ratio_range"] = [float(pairs.pv_to_load_ratio.min()), float(pairs.pv_to_load_ratio.max())]
checks["solar_farm_excluded"] = "pvfarm1" not in set(pairs.pv_id)

'''per bus quantities'''
#========================================================================

n = len(bi)
cust = np.zeros(n); load_kw = np.zeros(n)
pvh = np.zeros(n); pvh_kw = np.zeros(n); pv_kva = np.zeros(n)
np.add.at(cust, loads.idx.values, loads.numcust.values)
np.add.at(load_kw, loads.idx.values, loads.kw.values)
np.add.at(pvh, pairs.idx.values, 1)
np.add.at(pvh_kw, pairs.idx.values, pairs.load_kw.values)
np.add.at(pv_kva, pairs.idx.values, pairs.pv_kva.values)


'''normally operating forest (trees)'''
#========================================================================
closed = br[br.normal_status == 1]  # select normally closed branches only
G = nx.Graph()
G.add_nodes_from(bi.idx)                        # creating nodes using bus index
G.add_edges_from(zip(closed.idx1, closed.idx2)) # creating edges using normally closed branches

assert nx.is_forest(G) and nx.number_connected_components(G) == 3   # three connected components without cycles
roots = bi.loc[bi.is_source, "idx"].tolist()    # three substation roots

tin = np.full(n, -1); tout = np.full(n, -1); order = []     # tin --> node position when first visited
for r in roots:                                             # tout --> node position when last visited
    for node in nx.dfs_preorder_nodes(G, r):                # order --> node indexes in the order they are visited
        tin[node] = len(order); order.append(node)
    # tout = last preorder position inside each subtree
T = nx.dfs_tree(nx.compose_all([nx.dfs_tree(G, r) for r in roots]))


# finishing the subtree intervals, building cumulative totals, and linking each edge to its downstream
for node in reversed(order):
    kids = list(T.successors(node))         # finding children
    tout[node] = max([tin[node]] + [tout[k] for k in kids]) # calculatig the endpoint
order = np.array(order)         # converting traversal order into a NumPy array
cum = {k: np.concatenate([[0], np.cumsum(v[order])]) for k, v in    # culumative totals
       {"cust": cust, "load_kw": load_kw, "pvh": pvh, "pvh_kw": pvh_kw, "pv_kva": pv_kva,
        "buses": np.ones(n)}.items()}

'''calculating exposure for a failed pole'''
#========================================================================
eid_child = dict(zip(closed.edge_id, closed.child_bus.map(dict(zip(bi.bus, bi.idx))))) # matching edge id to child bus
checks["pole_edges_that_are_ties"] = int(pm.edge_id.isin(br[br.is_tie].edge_id).sum()) 

def exposure(edge_ids):
    """Totals over the buses cut off when the given closed edges are removed."""
    iv = sorted((tin[eid_child[e]], tout[eid_child[e]]) for e in edge_ids) # finds DFS interval disconnected
    merged = []     # stores combined intervals
    for a, b in iv:                       # union of nested / disjoint subtree intervals
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return {k: float(sum(c[b + 1] - c[a] for a, b in merged)) for k, c in cum.items()}
        # total over the merged intervals

'''one summary row per pole describing what loses substation supply if that pole fails'''
rows = []
edges_by_pole = pm.groupby("pole_id").edge_id.apply(list)   # grouping affected edges by pole
for p in poles.itertuples(index=False):
    e = exposure(edges_by_pole[p.pole_id])                  # exposure for each pole
    rows.append({
        "pole_id": p.pole_id,
        "feeder": p.feeder,
        "bus_idx": p.bus_idx,
        "depth": int(bi.depth[p.bus_idx]),
        "buses_disconnected": int(e["buses"]),
        "customers_disconnected": int(e["cust"]),
        "load_kw_disconnected": round(e["load_kw"], 3),
        "pv_homes_disconnected": int(e["pvh"]),
        "pv_home_load_kw_disconnected": round(e["pvh_kw"], 3),
        "pv_kva_disconnected": round(e["pv_kva"], 3),
    })
ex = pd.DataFrame(rows)     # creating exposure table
ex["pv_exposing"] = ex.pv_homes_disconnected > 0    # flag poles that affect rooftop-PV customers

'''checks (NetworkX)'''
#========================================================================
loads_idx = loads.set_index("idx")      # load table indexed by bus index
pv_idx = set(pairs.idx)                 # set of bus indexes with rooftop PV
src = set(roots)                        # three substation indexes

def exposure_nx(pole_id):
    H = G.copy()        # copy of normal operating graph
    rem = br.set_index("edge_id").loc[edges_by_pole[pole_id], ["idx1", "idx2"]] # retrieving the connections to remove
    H.remove_edges_from(rem.itertuples(index=False, name=None)) # removing edges
    live = set().union(*[nx.node_connected_component(H, s) for s in src]) # all bus reachable from source 
    dead = set(H.nodes) - live      # disconnected buses
    return len(dead), round(load_kw[list(dead)].sum(), 3), int(sum(1 for d in dead if d in pv_idx))
    # retuens: no.of disconnected buses, their total base demand, 
    # and no.of disconnected buses containing rooftop PV 

sample = list(rng.choice(poles.pole_id, 150, replace=False)) + \
         ex.nlargest(10, "load_kw_disconnected").pole_id.tolist()   # 150 randomly selected poles
mism = []                                       # comparing with the fast result
exi = ex.set_index("pole_id")
for p in sample:
    nb, kw, nh = exposure_nx(p)
    r = exi.loc[p]
    if (nb, nh) != (r.buses_disconnected, r.pv_homes_disconnected) or abs(kw - r.load_kw_disconnected) > 1e-6:
        mism.append(p)
checks["crosscheck_poles"] = len(sample)
checks["crosscheck_mismatches"] = mism

'''first pole after each substation'''
#========================================================================
first = []
for f, s in zip(["S1", "S2", "S3"], ["hvmv11sub1_lsb", "hvmv11sub2_lsb", "hvmv11sub3_lsb"]):
    r = ex[ex.feeder == f].nlargest(1, "load_kw_disconnected").iloc[0]  # highest-impact pole
    first.append({"feeder": f, "pole_id": r.pole_id, "buses_disconnected": int(r.buses_disconnected),
                      "feeder_buses": int((bi.feeder == f).sum()) - 1,
                      "load_kw_disconnected": r.load_kw_disconnected,
                      "feeder_load_kw": round(loads[loads.feeder == f].kw.sum(), 3)})
checks["first_pole_per_feeder"] = first

'''held-out poles (reserving some poles for testing)'''
#========================================================================
frac = CFG["outages"]["heldout_fraction"]
held = []
for (f, pvx), g in ex.groupby(["feeder", "pv_exposing"]):  # groug by feeder and whether their failure disconnects rooftop-PV customers
    k = round(frac * len(g))
    held += list(rng.choice(g.pole_id.values, k, replace=False))
ex["heldout"] = ex.pole_id.isin(held)
ex.to_csv(ST / "pole_exposure.csv", index=False)
ex.loc[ex.heldout, ["pole_id", "feeder", "pv_exposing"]].to_csv(ST / "heldout_poles.csv", index=False)
ex.loc[ex.pv_exposing, ["pole_id", "feeder", "heldout", "pv_homes_disconnected", "pv_kva_disconnected"]] \
  .to_csv(ST / "pv_target_poles.csv", index=False)

'''summary and checks'''
#========================================================================
summ = ex.groupby("feeder").agg(
    poles=("pole_id", "size"), pv_exposing_poles=("pv_exposing", "sum"), heldout_poles=("heldout", "sum"),
    heldout_pv_exposing=("pv_exposing", lambda s: int((s & ex.loc[s.index, "heldout"]).sum())))
feed = loads.groupby("feeder").agg(customers=("numcust", "sum"), load_kw=("kw", "sum"))
feed = feed.join(pairs.groupby("feeder").agg(pv_homes=("pv_id", "size"), pv_home_load_kw=("load_kw", "sum"),
                                             rooftop_pv_kva=("pv_kva", "sum")))
summ = feed.join(summ)
summ.loc["Total"] = summ.sum()
summ.round(1).to_csv(CHK / "02_feeder_summary.csv")
checks["feeder_summary"] = summ.round(1).reset_index().to_dict(orient="records")
checks["load_kw_disconnected_quantiles"] = ex.load_kw_disconnected.quantile([.1, .25, .5, .75, .9, .99]).round(2).to_dict()
checks["poles_disconnecting_no_load"] = int((ex.load_kw_disconnected == 0).sum())

verdict = {
    "177 rooftop PV systems, each paired with one load": checks["rooftop_pv_paired_to_one_load"] == 177 == len(roof),
    "solar farm excluded from backup": checks["solar_farm_excluded"],
    "no pole removes a tie switch": checks["pole_edges_that_are_ties"] == 0,
    "fast exposure matches NetworkX on 160 poles": len(mism) == 0,
    "first pole cuts off its whole feeder": all(r["buses_disconnected"] == r["feeder_buses"] and
                                                abs(r["load_kw_disconnected"] - r["feeder_load_kw"]) < 1e-3
                                                for r in first),
    "held-out share 15% +/- 1% per feeder": all(abs(ex[ex.feeder == f].heldout.mean() - frac) < 0.01
                                               for f in ["S1", "S2", "S3"]),
    "held-out set includes PV-exposing poles on every feeder": all(
        int((ex.heldout & ex.pv_exposing & (ex.feeder == f)).sum()) > 0 for f in ["S1", "S2", "S3"]),
}
checks["verdict"] = verdict
(CHK / "02_pv_exposure_checks.json").write_text(json.dumps(checks, indent=2, default=str))
md = ["# Task 2 checks: PV exposure", "", "| Check | Result |", "|---|---|"]
md += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in verdict.items()]
md += ["", "## Feeder summary", "", summ.round(1).to_markdown(), "",
       f"Poles that disconnect no load: {checks['poles_disconnecting_no_load']}",
       f"Load disconnected per pole, quantiles (kW): {checks['load_kw_disconnected_quantiles']}"]
(CHK / "02_pv_exposure_checks.md").write_text("\n".join(md) + "\n")
for k, v in verdict.items():
    print(f"{'PASS' if v else 'FAIL'}  {k}")

