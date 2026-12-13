from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

N_STATIC, N_STEP = 5, 16


def flag_keep_mask(static_dir, hide_flag_on):
    """1 where the de-energized flag is shown, 0 where it is hidden.

    hide_flag_on lists positions in each customer chain L -> X -> SX -> load, found from the tree, not from names:
      "sx" = the bus the load is connected to, "x" = its parent (transformer secondary), "l" = the parent of x
      (the primary bus at the tap). Example: ["sx", "x", "l"] hides the flag on all three.
    """
    import pandas as pd
    bi = pd.read_csv(Path(static_dir) / "bus_index.csv")
    keep = np.ones(len(bi), np.float32)
    if not hide_flag_on:
        return keep
    idx_of = dict(zip(bi.bus, bi.idx))
    parent = dict(zip(bi.bus, bi.parent_bus))
    sx = list(bi.bus[bi.has_load])
    x = [parent[b] for b in sx if isinstance(parent.get(b), str)]
    l_ = [parent[b] for b in x if isinstance(parent.get(b), str)]
    levels = {"sx": sx, "x": x, "l": l_}
    unknown = set(hide_flag_on) - set(levels)
    if unknown:
        raise ValueError(f"hide_flag_on accepts sx, x, l; got {sorted(unknown)}")
    for lev in hide_flag_on:
        keep[[idx_of[b] for b in levels[lev]]] = 0.0
    return keep


class ENSGraphDataset(torch.utils.data.Dataset):
    def __init__(self, store_path, split=None, use_deenergized_flag=True, use_edges=True,
                 targets=("ens_kwh", "pv_served_kwh"), hide_flag_on=None, static_dir=None):
        z = np.load(Path(store_path), allow_pickle=True)
        self.node_static = torch.from_numpy(z["node_static"])            # [N, 5]
        self.edge_index = torch.from_numpy(z["edge_index"])              # [2, 2E]
        self.edge_attr_static = torch.from_numpy(z["edge_attr_static"])  # [2E, 10]
        self.demand = z["demand_bus"]                                    # [7 slots, 16, N], scaled
        self.pv_blocks = z["pv_blocks"]                                  # [blocks, 16, sites], scaled
        self.site_bus = z["site_bus"]                                    # [sites] bus index, -1 = solar farm
        self.fail_ptr, self.fail_pos = z["fail_ptr"], z["fail_pos"]      # ragged: failed edge positions per scenario
        self.dead_bits = z["dead_bits"]                                  # [scenarios, ceil(N/8)] packed
        self.kw_scale = float(z["kw_scale"])
        self.n = int(z["n_nodes"])
        self.n_edge = self.edge_index.shape[1] // 2
        names = list(z["target_names"])
        self.t_cols = [names.index(t) for t in targets]
        self.targets = list(targets)
        self.use_flag, self.use_edges = use_deenergized_flag, use_edges

        s = {k: z[k] for k in ["sample_id", "scenario_row", "scenario_id", "split", "slot", "pv_block", "k",
                                "k_bin", "start_hour_utc", "y_raw"]}
        keep = np.ones(len(s["sample_id"]), bool) if split is None else np.isin(s["split"], np.atleast_1d(split))
        self.s = {k: v[keep] for k, v in s.items()}
        ok = self.site_bus >= 0
        self._sites, self._buses = np.flatnonzero(ok), self.site_bus[ok]
        # optional: hide the de-energized flag on some buses (receptive-field experiments).
        # A store can carry its own mask (the reduced graph does); otherwise it is built from hide_flag_on.
        self.hide_flag_on = list(hide_flag_on or [])
        if "flag_keep" in z.files:
            self.flag_keep = z["flag_keep"].astype(np.float32)
        elif not self.hide_flag_on:
            self.flag_keep = np.ones(self.n, np.float32)              # flag shown on every bus
        else:
            static_dir = static_dir or Path(store_path).resolve().parents[2] / "data" / "static"
            self.flag_keep = flag_keep_mask(static_dir, self.hide_flag_on)
        if len(self.flag_keep) != self.n:
            raise ValueError("flag mask does not match the number of nodes in the store")

    def __len__(self):
        return len(self.s["sample_id"])

    @property
    def num_node_features(self):
        return N_STATIC + 2 * N_STEP + (1 if self.use_flag else 0)

    @property
    def num_edge_features(self):
        return self.edge_attr_static.shape[1] + 1

    def dead_mask(self, scenario_row):
        return np.unpackbits(self.dead_bits[scenario_row])[: self.n].astype(bool)

    def __getitem__(self, i):
        r = int(self.s["scenario_row"][i])
        pv = np.zeros((self.n, N_STEP), np.float32)
        pv[self._buses] = self.pv_blocks[self.s["pv_block"][i]][:, self._sites].T
        parts = [self.node_static, torch.from_numpy(self.demand[self.s["slot"][i]].T.copy()), torch.from_numpy(pv)]
        if self.use_flag:
            flag = self.dead_mask(r).astype(np.float32) * self.flag_keep    # 0 on hidden buses
            parts.append(torch.from_numpy(flag).unsqueeze(1))
        x = torch.cat(parts, dim=1)

        if self.use_edges:
            failed = torch.zeros(2 * self.n_edge, 1)
            pos = torch.from_numpy(self.fail_pos[self.fail_ptr[r]:self.fail_ptr[r + 1]])
            failed[pos] = 1.0
            failed[pos + self.n_edge] = 1.0                              # both directions
            edge_index, edge_attr = self.edge_index, torch.cat([self.edge_attr_static, failed], dim=1)
        else:                                                            # DeepSets: no message passing
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, self.num_edge_features))

        y = torch.log1p(torch.from_numpy(self.s["y_raw"][i, self.t_cols].astype(np.float32))).unsqueeze(0)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, num_nodes=self.n,
                    sample_id=str(self.s["sample_id"][i]), scenario_id=str(self.s["scenario_id"][i]),
                    split=str(self.s["split"][i]), k=int(self.s["k"][i]), k_bin=str(self.s["k_bin"][i]),
                    start_hour_utc=int(self.s["start_hour_utc"][i]))