import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.outage import OutageTracer  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
P_, PR = CFG["paths"], CFG["profiles"]
ST, PV, SCD = ROOT / P_["static_dir"], ROOT / P_["pv_load_dir"], ROOT / P_["scenarios_dir"]
LAB, CHK = ROOT / P_["labels_dir"], ROOT / P_["checks_dir"]
LAB.mkdir(parents=True, exist_ok=True)
CHK.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(CFG["project"]["seed"] + 4)

DT = CFG["study"]["interval_minutes"] / 60.0          # 0.25 h
NSTEP = CFG["study"]["horizon_intervals"]             # 16
NREAL = PR["pv_realizations_per_context"]             # 5
FIRST_ROW = {19: 0, 20: 4, 21: 8, 22: 12, 23: 16, 0: 20, 1: 24}   # row of the load window for each start hour
NIGHT = (0, 1)
KB = CFG["outages"]["k_bins"]

# ------------------------------------------------------------------ inputs
sc = pd.read_csv(SCD / "scenarios.csv")
sc["k_bin"] = pd.cut(sc.k, [KB[0][0] - 0.5] + [hi + 0.5 for _, hi in KB],
                     labels=[f"{lo}-{hi}" for lo, hi in KB]).astype(str)   # rebuilt from k (robust to spreadsheets)
sc["start_hour_utc"] = pd.to_datetime(sc.start_time_utc).dt.hour
loads = pd.read_csv(ST / "loads.csv")
pairs = pd.read_csv(ST / "pv_load_pairs.csv")
tracer = OutageTracer(ST)

L = np.load(PV / PR["load_file"], allow_pickle=True)
P_kw = L["P_kw"].astype(np.float64) * PR["demand_level"]   # [40, 1275]; files are float32
load_names = list(L["load_names"])
H = np.load(PV / PR["pv_train_file"], allow_pickle=True)
HX, sites = H["X"].astype(np.float64), list(H["sites"])                  # [194, 16, 178] kW
hm = pd.read_csv(PV / "pv_realizations_historical_meta.csv")
D = np.load(PV / PR["pv_risk_file"], allow_pickle=True)
DX = D["X"].astype(np.float64)                                         # [502, 16, 178] kW
dm = pd.read_csv(PV / "pv_realizations_diffusion_meta.csv")
if list(D["sites"]) != sites:
    raise ValueError("site order differs between the historical and diffusion files")

# mapping Rachana's load order to my buses, and each rooftop PV to its own home (by name, never by position)
lo = loads.set_index("load_id").loc[load_names]
bus_of_load = lo.idx.to_numpy()
numcust = lo.numcust.to_numpy()
site_of_load = np.full(len(load_names), -1)
pos = {n: i for i, n in enumerate(load_names)}
for r in pairs.itertuples(index=False):               # pvfarm1 has no pair, so it is never used
    site_of_load[pos[r.load_id]] = sites.index(r.pv_id)
is_pv_home = site_of_load >= 0

# converting PV-site data into PV available at each home
def pv_at_homes(block):
    """[16, 178] PV block -> [16, n_loads] available PV at each home (0 for homes without PV)."""
    out = np.zeros((block.shape[0], len(load_names)))
    out[:, is_pv_home] = block[:, site_of_load[is_pv_home]]
    return out


def ens_pair(demand, pv):
    """demand, pv: [..., 16, n_cut] -> (ENS, ENS_noPV) in kWh."""
    return (np.maximum(demand - pv, 0.0).sum((-1, -2)) * DT, demand.sum((-1, -2)) * DT)


class BlockQueue:
    """Shuffled queue of PV blocks for one (start hour, split); every block is used about equally often."""

    def __init__(self, ids):
        self.ids, self.q = list(ids), []

    def take(self, n):
        out = []
        while len(out) < min(n, len(self.ids)):
            if not self.q:
                self.q = list(rng.permutation(self.ids))
            b = self.q.pop()
            if b not in out:
                out.append(b)
        return out


train_pool = hm[~hm.is_reference]
queues = {}
for (h, s), g in train_pool.groupby(["start_hour_utc", "split"]):
    queues[(h, s)] = BlockQueue(g.realization_id)

# ------------------------------------------------------------------ labels
rows, risk_ens, risk_ids, ref_ens, nopv_all, dead_cache = [], [], [], [], [], {}
for r in sc.itertuples(index=False):
    h = int(r.start_hour_utc)
    dead_bus = tracer.dead_mask(r.failed_poles.split(";"))
    cut = dead_bus[bus_of_load]                       # loads cut off from every substation
    dead_cache[r.scenario_id] = cut
    k0 = FIRST_ROW[h]
    dem = P_kw[k0:k0 + NSTEP][:, cut]                 # [16, n_cut]
    homes = np.flatnonzero(cut)

    blocks = queues[(h, "shared")].take(1) if h in NIGHT else queues[(h, r.split)].take(NREAL)
    for j, b in enumerate(blocks):
        pv = pv_at_homes(HX[b])[:, homes]
        ens, ens0 = ens_pair(dem, pv)
        rows.append({"sample_id": f"{r.scenario_id}_R{j}", "scenario_id": r.scenario_id, "split": r.split,
                      "start_time_utc": r.start_time_utc, "start_hour_utc": h, "hour_index": r.hour_index, "k": r.k,
                      "k_bin": r.k_bin, "pv_targeted": r.pv_targeted, "realization": j, "pv_block_id": int(b),
                      "pv_source_date": hm.source_date_mst[b], "customers_cut": int(numcust[cut].sum()),
                      "pv_homes_cut": int(is_pv_home[cut].sum()), "ens_kwh": round(float(ens), 4),
                      "ens_nopv_kwh": round(float(ens0), 4), "pv_served_kwh": round(float(ens0 - ens), 4)})

    # risk evaluation: every diffusion block for this start hour, plus the 30 Dec reference block
    ids = np.flatnonzero((dm.start_hour_utc == h).to_numpy())
    pvs = np.stack([pv_at_homes(DX[b])[:, homes] for b in ids])          # [n, 16, n_cut]
    e, e0 = ens_pair(dem[None], pvs)
    risk_ens.append(np.pad(e, (0, 100 - len(e)), constant_values=np.nan))
    risk_ids.append(np.pad(ids, (0, 100 - len(ids)), constant_values=-1))
    bref = int(hm.index[(hm.is_reference) & (hm.start_hour_utc == h)][0])
    ref_ens.append(float(ens_pair(dem, pv_at_homes(HX[bref])[:, homes])[0]))
    nopv_all.append(float(e0[0]))

lab = pd.DataFrame(rows)
lab["pv_saving_frac"] = np.where(lab.ens_nopv_kwh > 0, lab.pv_served_kwh / lab.ens_nopv_kwh, 0.0).round(5)
lab.to_csv(LAB / "labels.csv", index=False)
np.savez_compressed(LAB / "risk_labels.npz", scenario_id=sc.scenario_id.to_numpy(),
                    ens_diffusion_kwh=np.array(risk_ens), diffusion_block_id=np.array(risk_ids),
                    ens_reference_kwh=np.array(ref_ens), ens_nopv_kwh=np.array(nopv_all),
                    note=np.array("rows follow scenarios.csv; night hours have one block (other columns NaN, id -1)"))

# ------------------------------------------------------------------ checks
chk, v = {}, {}
chk["samples"] = len(lab)
chk["samples_by_split"] = lab.split.value_counts().to_dict()
per = lab.groupby("scenario_id").size()
exp_n = np.where(sc.set_index("scenario_id").loc[per.index].start_hour_utc.isin(NIGHT), 1, NREAL)
v["5 PV blocks per daytime scenario, 1 at night"] = bool((per.to_numpy() == exp_n).all())
v["every scenario labeled"] = set(per.index) == set(sc.scenario_id)

meta = hm.set_index("realization_id")
bs = meta.loc[lab.pv_block_id]
ok_split = np.where(lab.start_hour_utc.isin(NIGHT), bs.split.values == "shared", bs.split.values == lab.split.values)
v["PV block split matches scenario split (shared zero block at night)"] = bool(ok_split.all())
v["PV block start hour matches scenario"] = bool((bs.start_hour_utc.values == lab.start_hour_utc.values).all())
v["30 Dec reference blocks never used in samples"] = bool(not bs.is_reference.any())
v["distinct blocks within a scenario"] = bool(lab.groupby("scenario_id").pv_block_id.nunique().eq(per).all())

v["ENS >= 0 and finite"] = bool(np.isfinite(lab.ens_kwh).all() and (lab.ens_kwh >= 0).all())
v["ENS <= ENS_noPV"] = bool((lab.ens_kwh <= lab.ens_nopv_kwh + 1e-6).all())
zero_pv = bs.all_zero.values
v["ENS = ENS_noPV when the PV block is all zero"] = bool(np.allclose(lab.ens_kwh[zero_pv], lab.ens_nopv_kwh[zero_pv]))
v["ENS = ENS_noPV when no PV home is cut off"] = bool(np.allclose(lab.ens_kwh[lab.pv_homes_cut == 0],
                                                                  lab.ens_nopv_kwh[lab.pv_homes_cut == 0]))
v["ENS_noPV identical across a scenario's PV blocks"] = bool(lab.groupby("scenario_id").ens_nopv_kwh.nunique().eq(1).all())
zero_load = sc.scenario_id[sc.base_load_kw_cut == 0]
v["ENS = 0 where no load is cut off"] = bool((lab[lab.scenario_id.isin(zero_load)].ens_kwh == 0).all())
v["at least one PV block lowers ENS"] = bool((lab.pv_served_kwh > 0).any())

# Task 3 consistency: same cut-off customers (flat load = base kW; customer counts)
base_kw = lo.kw.to_numpy()
flat = np.array([base_kw[dead_cache[s]].sum() for s in sc.scenario_id])
v["cut-off base load equals Task 3 base_load_kw_cut"] = bool(np.allclose(flat, sc.base_load_kw_cut, atol=1e-2))
cust = np.array([numcust[dead_cache[s]].sum() for s in sc.scenario_id])
v["cut-off customers equal Task 3 customers_cut"] = bool((cust == sc.customers_cut.to_numpy()).all())
pvh = np.array([is_pv_home[dead_cache[s]].sum() for s in sc.scenario_id])
v["cut-off PV homes equal Task 3 pv_homes_cut"] = bool((pvh == sc.pv_homes_cut.to_numpy()).all())

# independent recomputation, one customer and one step at a time, for 40 random samples
sample = lab.sample(40, random_state=0)
diff = 0.0
for r in sample.itertuples(index=False):
    cut = dead_cache[r.scenario_id]
    k0 = FIRST_ROW[r.start_hour_utc]
    tot = 0.0
    for i in np.flatnonzero(cut):
        for t in range(NSTEP):
            d = P_kw[k0 + t, i]
            p = HX[r.pv_block_id, t, site_of_load[i]] if is_pv_home[i] else 0.0
            tot += max(d - p, 0.0) * DT
    diff = max(diff, abs(tot - r.ens_kwh))
v["loop recomputation matches (40 samples)"] = diff < 1e-3
chk["loop_max_abs_diff_kwh"] = diff

v["risk labels: 100 diffusion blocks per daytime scenario"] = bool(
    all(np.isfinite(e).sum() == (1 if h in NIGHT else 100) for e, h in zip(risk_ens, sc.start_hour_utc)))
re_ = np.array(risk_ens)
v["risk labels: ENS <= ENS_noPV"] = bool(np.nanmax(re_ - np.array(nopv_all)[:, None]) <= 1e-6)

use = lab[~lab.start_hour_utc.isin(NIGHT)].groupby(["start_hour_utc", "split", "pv_block_id"]).size()
chk["block_use_min_max_by_split"] = use.groupby(level=1).agg(["min", "max"]).to_dict(orient="index")
chk["ens_kwh_quantiles"] = lab.ens_kwh.quantile([0, .05, .25, .5, .75, .95, 1]).round(1).to_dict()
chk["median_ens_kwh_by_k_bin"] = lab.groupby("k_bin").ens_kwh.median().round(1).to_dict()
cutpv = lab[lab.pv_homes_cut > 0]
chk["median_pv_saving_pct_by_start_hour_when_pv_homes_cut"] = (100 * cutpv.groupby("start_hour_utc")
                                                               .pv_saving_frac.median()).round(2).to_dict()
chk["max_pv_saving_pct"] = round(100 * lab.pv_saving_frac.max(), 2)
spread = lab[~lab.start_hour_utc.isin(NIGHT)].groupby("scenario_id").ens_kwh.agg(lambda x: (x.max() - x.min()) / x.mean()
                                                                                   if x.mean() > 0 else 0)
chk["median_relative_spread_across_pv_blocks_pct"] = round(100 * float(spread.median()), 3)
chk["verdict"] = v
(CHK / "04_labels_checks.json").write_text(json.dumps(chk, indent=2, default=str))

md = ["# Task 4 checks: ENS labels", "", "| Check | Result |", "|---|---|"]
md += [f"| {k} | {'PASS' if ok else 'FAIL'} |" for k, ok in v.items()]
md += ["", f"- Samples: {chk['samples']} {chk['samples_by_split']}",
       f"- ENS quantiles (kWh): {chk['ens_kwh_quantiles']}",
       f"- Median ENS by k bin (kWh): {chk['median_ens_kwh_by_k_bin']}",
       f"- Median PV saving (%) by start hour, samples cutting PV homes: "
       f"{chk['median_pv_saving_pct_by_start_hour_when_pv_homes_cut']}",
       f"- Largest PV saving: {chk['max_pv_saving_pct']}%",
       f"- Median spread of ENS across a scenario's PV blocks: {chk['median_relative_spread_across_pv_blocks_pct']}%",
       f"- Block use (min, max) per split: {chk['block_use_min_max_by_split']}"]
(CHK / "04_labels_checks.md").write_text("\n".join(md) + "\n")
for k, ok in v.items():
    print(f"{'PASS' if ok else 'FAIL'}  {k}")
