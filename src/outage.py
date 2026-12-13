from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


class OutageTracer:
    def __init__(self, static_dir):
        st = Path(static_dir)
        self.bi = pd.read_csv(st / "bus_index.csv")
        self.br = pd.read_csv(st / "branches.csv")
        pm = pd.read_csv(st / "pole_component_map.csv")
        n = len(self.bi)
        closed = self.br[self.br.normal_status == 1]
        g = nx.Graph()
        g.add_nodes_from(self.bi.idx)
        g.add_edges_from(zip(closed.idx1, closed.idx2))
        if not (nx.is_forest(g) and nx.number_connected_components(g) == 3):
            raise ValueError("operating network must be three trees (ties open)")
        roots = self.bi.loc[self.bi.is_source, "idx"].tolist()
        tin = np.full(n, -1)
        tout = np.full(n, -1)
        order = []
        children = {}
        for r in roots:
            for v in nx.dfs_preorder_nodes(g, r):
                tin[v] = len(order)
                order.append(v)
            # In a tree, the parent of every bus is fixed by the root, so the DFS tree edges are the
            # parent -> child links that define each subtree.
            for parent, child in nx.dfs_edges(g, r):
                children.setdefault(parent, []).append(child)
        for v in reversed(order):
            tout[v] = max([tin[v]] + [tout[c] for c in children.get(v, [])])
        self.n, self.tin, self.tout = n, tin, tout
        self.order = np.array(order)
        idx_of = dict(zip(self.bi.bus, self.bi.idx))
        self.edge_child = dict(zip(closed.edge_id, closed.child_bus.map(idx_of)))
        self.pole_edges = pm.groupby("pole_id").edge_id.apply(list).to_dict()

    # ---------------------------------------------------------------- intervals
    def intervals_for_edges(self, edge_ids):
        iv = sorted((self.tin[self.edge_child[e]], self.tout[self.edge_child[e]]) for e in edge_ids)
        merged = []
        for a, b in iv:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return merged

    def intervals_for_poles(self, poles):
        return self.intervals_for_edges([e for p in poles for e in self.pole_edges[p]])

    def failed_edges(self, poles):
        return sorted({e for p in poles for e in self.pole_edges[p]})

    def dead_mask(self, poles):
        """Boolean array over bus indexes: True where the bus is cut off from every substation."""
        mask = np.zeros(self.n, dtype=bool)
        for a, b in self.intervals_for_poles(poles):
            mask[self.order[a:b + 1]] = True
        return mask

    # ---------------------------------------------------------------- totals
    def prefix(self, per_bus_values):
        """Prefix sums of a per-bus quantity in DFS order, for fast totals over cut-off buses."""
        return np.concatenate([[0.0], np.cumsum(np.asarray(per_bus_values, dtype=float)[self.order])])

    @staticmethod
    def total(prefix, intervals):
        return float(sum(prefix[b + 1] - prefix[a] for a, b in intervals))
