import json
import pickle
import re
from collections import defaultdict
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "static"
CHK = ROOT / "results" / "checks"
OUT.mkdir(parents=True, exist_ok=True)
CHK.mkdir(parents=True, exist_ok=True)

FT_TO_M = 0.3048  # feet to meters
SOURCES = {"S1": "hvmv11sub1_lsb", "S2": "hvmv11sub2_lsb", "S3": "hvmv11sub3_lsb"}
UPSTREAM_SEED = "sourcebus"  # the 115 kV circuit source bus

def bus_of(s):                                  # Standardize bus names to 
    return str(s).split(".")[0].strip().lower() # lowercase and remove any 
                                                # suffixes after a period

def pair_key(a, b):                             # identify undirected connection
    return tuple(sorted((a, b)))


''' Loading the results from Networkx graph'''
#========================================================================
nodes = pd.read_csv(RAW / "graph/active_graph_nodes.csv")      # buses and their attributes
edges = pd.read_csv(RAW / "graph/active_graph_edges.csv")      # bus-to-bus connections  
lines = pd.read_csv(RAW / "graph/all_line_switch_objects.csv") # individual DSS lines and switches  
xfl = pd.read_csv(RAW / "graph/transformer_topology_links.csv")# transformer topology links
pse = pd.read_csv(RAW / "graph/physical_support_graph_edges.csv")# reduced graph
inv = pd.read_csv(RAW / "poles/complete_physical_support_inventory.csv")# physical pole inventory

for df, cols in [(nodes, ["bus"]), (edges, ["bus1", "bus2"]), (lines, ["bus1", "bus2", "name"]),
                 (xfl, ["bus1", "bus2", "name"])]:
    for c in cols:
        df[c] = df[c].astype(str).str.strip().str.lower()

checks = {}

''' removing the upstream source bus from the graph'''
#========================================================================
G_all = nx.from_pandas_edgelist(edges, "bus1", "bus2")     # create connections from the edge table
G_all.add_nodes_from(nodes.bus)                            # checks for every bus
H = G_all.copy()                                           # temporary copy
H.remove_nodes_from(SOURCES.values())                      # removing the three source buses
upstream = set(nx.node_connected_component(H, UPSTREAM_SEED)) # buses still connected to the source bus (24)
pd.DataFrame({"bus": sorted(upstream)}).to_csv(OUT / "upstream_removed.csv", index=False)
checks["upstream_buses_removed"] = len(upstream)

keep_nodes = nodes[~nodes.bus.isin(upstream)].copy()    # keeps buses outside the upstream set
keep_edges = edges[~(edges.bus1.isin(upstream) | edges.bus2.isin(upstream))].copy()

# the three substation buses remain in the final network

'''attaching equipment information to graph edges'''
#========================================================================
#element groups by bus pair
pair_elements = defaultdict(list)
for r in lines.itertuples(index=False):
    pair_elements[pair_key(r.bus1, r.bus2)].append(("line", r.name))
for r in xfl.drop_duplicates(["name", "bus1", "bus2"]).itertuples(index=False):
    pair_elements[pair_key(r.bus1, r.bus2)].append(("transformer", r.name))

line_by_name = lines.set_index("name")
xf_flags = xfl.groupby("name")[["is_regulator", "is_poletop_regulator", "is_substation_regulator",
                                "is_service_transformer"]].max()


def edge_attributes(b1, b2):
    els = pair_elements.get(pair_key(b1, b2), [])
    line_els = [n for t, n in els if t == "line"]
    xf_els = [n for t, n in els if t == "transformer"]
    if line_els:
        rows = line_by_name.loc[line_els]
        cons = set(rows.construction)
        if "switch" in cons:
            dtype = "switch"
        elif len(cons) == 1:
            dtype = {"overhead": "overhead_line", "underground": "underground_line",
                     "secondary_service": "service_line", "device_link": "device_link",
                     "unknown": "unknown_line"}[cons.pop()]
        else:
            dtype = "mixed_line"
        units = set(rows.units.dropna())
        assert units <= {"ft"}, f"unexpected length units {units}"
        length_m = float(rows.length_ft.max()) * FT_TO_M
        phases = int(rows.phases.sum()) if len(rows) > 1 and dtype == "device_link" else int(rows.phases.max())
    elif xf_els:
        fl = xf_flags.loc[xf_els]
        dtype = "regulator" if bool(fl.is_regulator.any()) else "transformer"
        length_m, phases = 0.0, None
    else:
        dtype, length_m, phases = "unmatched", None, None
    return dtype, length_m, phases, line_els + xf_els

rows = []
for r in keep_edges.itertuples(index=False):
    dtype, length_m, phases, els = edge_attributes(r.bus1, r.bus2)
    rows.append({"bus1": r.bus1, "bus2": r.bus2, "device_type": dtype, "normal_status": 1, "is_tie": False,
                 "length_m": length_m, "phases": phases, "n_elements": len(els), "element_names": ";".join(els)})

''' adding normally open tie switches to the graph edges'''
#========================================================================
ties = lines[lines.switch_state == "open"]
for r in ties.itertuples(index=False):
    rows.append({"bus1": r.bus1, "bus2": r.bus2, "device_type": "switch", "normal_status": 0, "is_tie": True,
                 "length_m": 0.0, "phases": int(r.phases), "n_elements": 1, "element_names": r.name})
br = pd.DataFrame(rows)
checks["edges_closed"] = int((br.normal_status == 1).sum())
checks["edges_open_ties"] = int(br.is_tie.sum())
checks["edges_unmatched_to_dss"] = int((br.device_type == "unmatched").sum())

'''feeders, depth, orientation'''
#========================================================================
feeder_of = dict(zip(keep_nodes.bus, keep_nodes.feeder))
G_op = nx.Graph()                       # creating undirected graph
G_op.add_nodes_from(keep_nodes.bus)     # add all retained buses
                                        # add only normally closed connections
G_op.add_edges_from(br[br.normal_status == 1][["bus1", "bus2"]].itertuples(index=False, name=None))
comps = list(nx.connected_components(G_op))     # graph with only closed connections
comp_report = []
depth, parent = {}, {}
for c in comps:
    srcs = [s for s in SOURCES.values() if s in c]
    labels = pd.Series([feeder_of[b] for b in c]).value_counts().to_dict()
    comp_report.append({"n_buses": len(c), "sources": srcs, "feeder_labels": labels})
    if len(srcs) == 1:
        for par, child in nx.bfs_edges(G_op, srcs[0]):
            parent[child] = par
        depth.update(nx.single_source_shortest_path_length(G_op, srcs[0]))
checks["components_ties_open"] = comp_report

G_tie = G_op.copy()
G_tie.add_edges_from(br[br.is_tie][["bus1", "bus2"]].itertuples(index=False, name=None))
# G_tie is a separate copy of the original normally operating graph used to test what happens
# if we close all tie switches. 
checks["components_ties_closed"] = nx.number_connected_components(G_tie)
# expected tesult is 1
checks["operational_graph_is_forest"] = nx.is_forest(G_op)
# the graph should be forest. We have used G_op for checking forest.

''' stable integer bus index'''
#========================================================================
bi = keep_nodes[["bus", "feeder", "longitude", "latitude"]].copy()
bi["is_source"] = bi.bus.isin(SOURCES.values())
bi["depth"] = bi.bus.map(depth)
bi["parent_bus"] = bi.bus.map(parent)
bi = bi.sort_values(["feeder", "depth", "bus"]).reset_index(drop=True)
# each bus receives an integer index
# GNN uses integer positions
bi.insert(0, "idx", range(len(bi)))
idx_of = dict(zip(bi.bus, bi.idx))

br["idx1"] = br.bus1.map(idx_of)
br["idx2"] = br.bus2.map(idx_of)
br["feeder1"] = br.bus1.map(feeder_of)
br["feeder2"] = br.bus2.map(feeder_of)
# parent/child orientation for normally closed edges (ties have none)
pc = []
for r in br.itertuples(index=False):
    if r.is_tie:
        pc.append((None, None))
    elif parent.get(r.bus2) == r.bus1:
        pc.append((r.bus1, r.bus2))
    elif parent.get(r.bus1) == r.bus2:
        pc.append((r.bus2, r.bus1))
    else:
        pc.append((None, None))
br["parent_bus"], br["child_bus"] = zip(*pc)
br = br.sort_values(["is_tie", "feeder1", "idx1", "idx2"]).reset_index(drop=True)
br.insert(0, "edge_id", [f"E{i:05d}" for i in range(len(br))])
checks["closed_edges_without_orientation"] = int(((~br.is_tie) & br.parent_bus.isna()).sum())

'''map DSS equipment to graph edges'''

edge_of_pair = {pair_key(r.bus1, r.bus2): r.edge_id for r in br.itertuples(index=False)}
look = []
for r in lines.itertuples(index=False):
    look.append(("line", r.name, r.bus1, r.bus2))
for r in xfl.drop_duplicates(["name", "bus1", "bus2"]).itertuples(index=False):
    look.append(("transformer", r.name, r.bus1, r.bus2))
lk = pd.DataFrame(look, columns=["element_type", "element_name", "bus1", "bus2"])
lk["edge_id"] = [edge_of_pair.get(pair_key(a, b)) for a, b in zip(lk.bus1, lk.bus2)]
lk["status"] = ["edge" if isinstance(e, str) else ("upstream" if (a in upstream or b in upstream) else "missing")
                for e, a, b in zip(lk.edge_id, lk.bus1, lk.bus2)]
checks["element_lookup_status"] = lk.status.value_counts().to_dict()
lk.to_csv(OUT / "element_edge_lookup.csv", index=False)

''' equipment ratings from DSS'''

def dss_objects(path):
    """Yield (class, name, {prop: value}) for every 'new' command, joining '~' continuations."""
    cmds, cur = [], None
    for raw in Path(path).read_text().splitlines():
        line = raw.split("!")[0].strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("~"):
            if cur is not None:
                cur += " " + line[1:]
            continue
        if cur is not None:
            cmds.append(cur)
        cur = line if line.lower().startswith("new ") else None
    if cur is not None:
        cmds.append(cur)
    for c in cmds:
        m = re.match(r"new\s+(\w+)\.(\S+)\s*(.*)", c, re.IGNORECASE)
        if m:
            props = {k.lower(): v for k, v in re.findall(r"([\w%]+)\s*=\s*(\S+)", m.group(3))}
            yield m.group(1).lower(), m.group(2).lower(), props


dss = list(dss_objects(RAW / "dss/ieee9500_base.dss"))
fnum = lambda v: float(v) if v is not None else None

loads, pvs, srcs, caps = [], [], [], []
for cls, name, p in dss:
    if cls == "load":
        b = bus_of(p["bus1"])
        kw = fnum(p.get("kw"))
        kvar = fnum(p.get("kvar"))
        if kvar is None and "pf" in p:
            pf = float(p["pf"])
            kvar = kw * ((1 - pf ** 2) ** 0.5) / pf
        loads.append({"load_id": name, "bus": b, "phases": int(p.get("phases", 3)), "kw": kw, "kvar": kvar,
                      "numcust": int(float(p.get("numcust", 1))), "kv": fnum(p.get("kv")),
                      "model": int(p.get("model", 1))})
    elif cls == "pvsystem":
        pvs.append({"pv_id": name, "bus": bus_of(p["bus1"]), "phases": int(p.get("phases", 3)),
                    "kva": fnum(p.get("kva")), "pmpp": fnum(p.get("pmpp")), "kv": fnum(p.get("kv")),
                    "pf": fnum(p.get("pf"))})
    elif cls in ("generator", "storage"):
        srcs.append({"source_id": name, "source_type": cls, "bus": bus_of(p["bus1"]),
                     "phases": int(p.get("phases", 3)), "kva": fnum(p.get("kva")),
                     "kw_dispatch_base": fnum(p.get("kw", 0)), "kwh_rated": fnum(p.get("kwhrated")),
                     "kv": fnum(p.get("kv"))})
    elif cls == "capacitor":
        caps.append({"cap_id": name, "bus": bus_of(p["bus1"]), "phases": int(p.get("phases", 3)),
                         "kvar": fnum(p.get("kvar")), "kv": fnum(p.get("kv"))})

loads, pvs, srcs, caps = map(pd.DataFrame, (loads, pvs, srcs, caps))
for df in (loads, pvs, srcs, caps):
    df["idx"] = df.bus.map(idx_of)
    df["feeder"] = df.bus.map(feeder_of)
pvs = pvs.sort_values(["feeder", "idx", "pv_id"]).reset_index(drop=True)
pvs.insert(0, "pv_order", range(len(pvs)))   # the site order for Rachana's [windows, 16, sites] tensors

checks["device_counts"] = {"loads": len(loads), "pv": len(pvs),
                           "generators": int((srcs.source_type == "generator").sum()),
                           "storage": int((srcs.source_type == "storage").sum()), "capacitors": len(caps)}
checks["devices_not_on_ml_graph"] = {n: int(df.idx.isna().sum()) for n, df in
                                     [("loads", loads), ("pv", pvs), ("sources", srcs), ("capacitors", caps)]}
checks["duplicate_device_ids"] = {n: int(df.iloc[:, 0 if n != "pv" else 1].duplicated().sum()) for n, df in
                                  [("loads", loads), ("pv", pvs), ("sources", srcs)]}
checks["load_kw_by_feeder"] = loads.groupby("feeder").kw.sum().round(1).to_dict()
checks["pv_kva_by_feeder"] = pvs.groupby("feeder").kva.sum().round(1).to_dict()


''' mapping each pole to affected graph edges'''
site_to_pole = dict(zip(inv.support_site_id, inv.physical_support_id))
pmap = []
for r in pse.itertuples(index=False):
    names = str(r.original_element_names).lower().split(";")
    for site in (r.endpoint_a_support_site_id, r.endpoint_b_support_site_id):
        if isinstance(site, str) and site in site_to_pole:
            for n in names:
                pmap.append({"pole_id": site_to_pole[site], "support_site_id": site,
                             "connection_type": r.connection_type, "element_name": n})
pm = pd.DataFrame(pmap)
el_edge = lk.drop_duplicates("element_name").set_index("element_name")
pm["edge_id"] = pm.element_name.map(el_edge.edge_id)
pm["lookup_status"] = pm.element_name.map(el_edge.status).fillna("not_found")
checks["pole_map_element_status"] = pm.lookup_status.value_counts().to_dict()
pm = pm.dropna(subset=["edge_id"]).drop_duplicates(["pole_id", "edge_id"])
pm = pm[["pole_id", "support_site_id", "connection_type", "edge_id", "element_name"]]
pm.to_csv(OUT / "pole_component_map.csv", index=False)

poles = inv[["physical_support_id", "support_site_id", "bus_name", "feeder", "longitude", "latitude",
             "pole_height_ft"]].rename(columns={"physical_support_id": "pole_id"})
poles["bus_name"] = poles.bus_name.str.lower()
poles["bus_idx"] = poles.bus_name.map(idx_of)
poles["n_edges_removed"] = poles.pole_id.map(pm.groupby("pole_id").edge_id.nunique()).fillna(0).astype(int)
poles.to_csv(OUT / "poles.csv", index=False)
checks["poles_total"] = len(poles)
checks["poles_by_feeder"] = poles.feeder.value_counts().to_dict()
checks["poles_removing_no_edge"] = poles.loc[poles.n_edges_removed == 0, "pole_id"].tolist()
checks["poles_bus_not_on_graph"] = int(poles.bus_idx.isna().sum())

''' saving the results'''
bi["has_load"] = bi.idx.isin(loads.idx)
bi["has_pv"] = bi.idx.isin(pvs.idx)
bi["has_source_device"] = bi.idx.isin(srcs.idx)
bi.to_csv(OUT / "bus_index.csv", index=False)
br.to_csv(OUT / "branches.csv", index=False)
loads.to_csv(OUT / "loads.csv", index=False)
pvs.to_csv(OUT / "pv_sites.csv", index=False)
srcs.to_csv(OUT / "sources.csv", index=False)
caps.to_csv(OUT / "capacitors.csv", index=False)

G_ml = nx.Graph()
for r in bi.itertuples(index=False):
    G_ml.add_node(r.idx, bus=r.bus, feeder=r.feeder, is_source=bool(r.is_source))
for r in br.itertuples(index=False):
    G_ml.add_edge(r.idx1, r.idx2, edge_id=r.edge_id, device_type=r.device_type,
                  normal_status=r.normal_status, length_m=r.length_m)
with open(OUT / "ml_graph.pkl", "wb") as f:
    pickle.dump(G_ml, f)

checks["buses_in_ml_graph"] = len(bi)
checks["buses_by_feeder"] = bi.feeder.value_counts().to_dict()
checks["device_type_counts"] = br.device_type.value_counts().to_dict()
checks["ties_by_feeder_pair"] = br[br.is_tie].apply(lambda r: "-".join(sorted([r.feeder1, r.feeder2])),
                                                     axis=1).value_counts().to_dict()

''' validation reports'''
dss_load_kw = {"S1": 3237.9, "S2": 4476.2, "S3": 4588.3}
verdict = {
    "3 feeders, one source each (ties open)": len(comp_report) == 3 and all(len(c["sources"]) == 1 for c in comp_report),
    "feeder labels pure within each component": all(len(c["feeder_labels"]) == 1 for c in comp_report),
    "1 component with ties closed": checks["components_ties_closed"] == 1,
    "operational graph is a forest": checks["operational_graph_is_forest"],
    "every edge matched to DSS elements": checks["edges_unmatched_to_dss"] == 0,
    "every DSS line/transformer on an edge or upstream": checks["element_lookup_status"].get("missing", 0) == 0,
    "all devices on the ML graph": sum(checks["devices_not_on_ml_graph"].values()) == 0,
    "device counts 1275 / 178 / 9 / 2": (len(loads), len(pvs), checks["device_counts"]["generators"],
                                         checks["device_counts"]["storage"]) == (1275, 178, 9, 2),
    "load kW by feeder matches DSS": all(abs(checks["load_kw_by_feeder"][k] - v) < 0.5 for k, v in dss_load_kw.items()),
    "2392 poles, all on the ML graph": len(poles) == 2392 and checks["poles_bus_not_on_graph"] == 0,
    "every pole removes an edge (except flagged)": len(checks["poles_removing_no_edge"]) <= 2,
    "all closed edges oriented parent->child": checks["closed_edges_without_orientation"] == 0,
}
checks["verdict"] = verdict
(CHK / "01_prepare_ml_graph_checks.json").write_text(json.dumps(checks, indent=2, default=str))

md = ["# Task 1 checks: prepare the ML graph", "", "| Check | Result |", "|---|---|"]
md += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in verdict.items()]
md += ["", "## Key numbers", "",
       f"- Upstream buses removed: {checks['upstream_buses_removed']}",
       f"- Buses in ML graph: {checks['buses_in_ml_graph']} {checks['buses_by_feeder']}",
       f"- Edges: {checks['edges_closed']} closed + {checks['edges_open_ties']} open ties",
       f"- Edge types: {checks['device_type_counts']}",
       f"- Ties by feeder pair: {checks['ties_by_feeder_pair']}",
       f"- Load kW by feeder: {checks['load_kw_by_feeder']}",
       f"- PV kVA by feeder: {checks['pv_kva_by_feeder']}",
       f"- Element lookup: {checks['element_lookup_status']}",
       f"- Poles by feeder: {checks['poles_by_feeder']}",
       f"- Poles removing no edge: {checks['poles_removing_no_edge']}"]
(CHK / "01_prepare_ml_graph_checks.md").write_text("\n".join(md) + "\n")

for k, v in verdict.items():
    print(f"{'PASS' if v else 'FAIL'}  {k}")