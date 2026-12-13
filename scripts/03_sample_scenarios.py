''' 
For generating synthetic pole-failure scenarios.
Each scenario spacifies:
-> which pole fails
-> when the outage starts
-> whether it belongs to training, validation, or testing
-> which electrical edges are removed
-> how much base demand and rooftop-PV capacity lose their substation connection

7 start hours x 150 scenarios = 1,050 scenarios

'''

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.outage import OutageTracer
# OutageTracer contains the DFS-based outage calculations

CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
P, O, SP = CFG["paths"], CFG["outages"], CFG["split"]
ST = ROOT / P["static_dir"]
SC = ROOT / "data" / "scenarios"
CHK = ROOT / P["checks_dir"]
SC.mkdir(parents=True, exist_ok=True)
CHK.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(CFG["project"]["seed"] + 3)   # Task-specific stream derived from the project seed

FEEDERS = ["S1", "S2", "S3"]
SPLITS = ["train", "val", "test"]
hours = CFG["study"]["start_times_utc"]
n_hour = O["target_contexts_per_start_hour"]
bins = [tuple(b) for b in O["k_bins"]]
bin_w = np.array(O["k_bin_weights"], dtype=float)
feeder_w = O["feeder_weights"]
pv_share = O["pv_targeted_share"]

'''loading pole information and the outage tracer'''
ex = pd.read_csv(ST / "pole_exposure.csv")
pv_pool = pd.read_csv(ST / "pv_target_poles.csv")
tracer = OutageTracer(ST)
feeder_of = dict(zip(ex.pole_id, ex.feeder))

''' exact allocation helper'''
#========================================================================

def allocate(total, weights, offset=0):
    """split an integer total by weights with the largest-remainder rule; ties rotate with `offset`."""
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    raw = total * w
    base = np.floor(raw).astype(int)
    rem = total - base.sum()
    order = sorted(range(len(w)), key=lambda i: (-(raw[i] - base[i]), (i - offset) % len(w)))
    for i in order[:rem]:
        base[i] += 1
    return base

# scenarios per hour and split (train 70%, val/test 15% each)
split_counts = {}
for h in range(len(hours)):
    tr = round(SP["train_fraction"] * n_hour)
    rest = n_hour - tr
    va = rest // 2 + (rest % 2 if h % 2 else 0)
    split_counts[h] = {"train": tr, "val": va, "test": rest - va}

# PV-targeted counts: exact total per split over all hours, spread over the hours
pv_counts = {}
for s in SPLITS:
    per_hour = [split_counts[h][s] for h in range(len(hours))]
    total = round(pv_share * sum(per_hour))
    alloc = allocate(total, per_hour, offset=SPLITS.index(s))
    for h in range(len(hours)):
        pv_counts[(h, s)] = int(alloc[h])


# balanced-coverage pole queues
class PoleQueue:        # shuffled lists of poles for sampling outage scenarios
    """Shuffled queue; refilled with a new shuffle when empty, so every pole is used about equally often."""

    def __init__(self, poles):
        self.poles = list(poles)
        self.q = []

    def take(self, exclude):
        for _ in range(2 * len(self.poles) + 2):
            if not self.q:
                self.q = list(rng.permutation(self.poles))
            p = self.q.pop()
            if p not in exclude:
                return p
        raise RuntimeError("no available pole")


pool_of_split = {"train": "seen", "val": "seen", "test": "heldout"}
queues, pv_queues = {}, {}
for pool, mask in [("seen", ~ex.heldout), ("heldout", ex.heldout)]:
    for f in FEEDERS:
        queues[(pool, f)] = PoleQueue(ex.pole_id[mask & (ex.feeder == f)])
    pv_queues[pool] = PoleQueue(pv_pool.pole_id[pv_pool.heldout == (pool == "heldout")])


'''sampling'''  # generating outage scenario table
#========================================================================
seen_sets = set()
rows = []
sid = 0
for h, t0 in enumerate(hours):
    for s in SPLITS:
        n = split_counts[h][s]
        nb = allocate(n, bin_w, offset=h + SPLITS.index(s))
        ks, kbin = [], []
        for (lo, hi), c in zip(bins, nb):
            ks += list(rng.integers(lo, hi + 1, size=c))
            kbin += [f"{lo}-{hi}"] * c
        targeted = np.zeros(n, dtype=bool)
        targeted[rng.choice(n, pv_counts[(h, s)], replace=False)] = True
        # exact feeder deck for the non-targeted failure slots of this hour and split
        n_slots = int(sum(k - (1 if t else 0) for k, t in zip(ks, targeted)))
        deck = np.repeat(FEEDERS, allocate(n_slots, [feeder_w[f] for f in FEEDERS], offset=h))
        deck = list(rng.permutation(deck))
        pool = pool_of_split[s]
        for k, kb, t in zip(ks, kbin, targeted):
            need = int(k) - (1 if t else 0)
            slots = [deck.pop() for _ in range(need)]
            for attempt in range(200):
                chosen = []
                if t:
                    chosen.append(pv_queues[pool].take(set()))
                for f in slots:
                    chosen.append(queues[(pool, f)].take(set(chosen)))
                key = frozenset(chosen)
                if key not in seen_sets:
                    break
            else:
                raise RuntimeError("could not find a new failed set")
            seen_sets.add(key)
            sid += 1
            rows.append({"scenario_id": f"SC{sid:05d}", "start_time_utc": t0, "hour_index": h, "split": s,
                             "k": int(k), "k_bin": kb, "pv_targeted": bool(t), "failed_poles": ";".join(sorted(chosen))})

sc = pd.DataFrame(rows)

'''failed edges and base-load summary'''
#========================================================================
# adding the consequences of each outage to the scenario table
loads = pd.read_csv(ST / "loads.csv")
pairs = pd.read_csv(ST / "pv_load_pairs.csv")
per_bus = {k: np.zeros(tracer.n) for k in ["cust", "kw", "pvh", "pvh_kw", "pv_kva", "bus"]}
np.add.at(per_bus["cust"], loads.idx, loads.numcust)
np.add.at(per_bus["kw"], loads.idx, loads.kw)
np.add.at(per_bus["pvh"], pairs.idx, 1)
np.add.at(per_bus["pvh_kw"], pairs.idx, pairs.load_kw)
np.add.at(per_bus["pv_kva"], pairs.idx, pairs.pv_kva)
per_bus["bus"][:] = 1
pre = {k: tracer.prefix(v) for k, v in per_bus.items()}

fe, summ = [], []
for r in sc.itertuples(index=False):
    poles = r.failed_poles.split(";")
    edges = tracer.failed_edges(poles)
    iv = tracer.intervals_for_poles(poles)
    cnt = Counter(feeder_of[p] for p in poles)
    fe.append(";".join(edges))
    summ.append({"n_failed_edges": len(edges), "n_S1": cnt["S1"], "n_S2": cnt["S2"], "n_S3": cnt["S3"],
                     "buses_cut": int(tracer.total(pre["bus"], iv)), "customers_cut": int(tracer.total(pre["cust"], iv)),
                     "base_load_kw_cut": round(tracer.total(pre["kw"], iv), 3),
                     "pv_homes_cut": int(tracer.total(pre["pvh"], iv)),
                     "pv_home_load_kw_cut": round(tracer.total(pre["pvh_kw"], iv), 3),
                     "pv_kva_cut": round(tracer.total(pre["pv_kva"], iv), 3)})
sc["failed_edges"] = fe
sc = pd.concat([sc, pd.DataFrame(summ)], axis=1)
sc.to_csv(SC / "scenarios.csv", index=False)

'''checks'''
#========================================================================
held = set(ex.pole_id[ex.heldout])
pvset = set(pv_pool.pole_id)
poles_of = sc.failed_poles.str.split(";")
checks = {}
checks["scenarios"] = len(sc)
checks["per_hour_split"] = sc.groupby(["hour_index", "split"]).size().unstack().to_dict(orient="index")
checks["per_split"] = sc.split.value_counts().to_dict()
checks["k_bin_counts"] = sc.groupby(["split", "k_bin"]).size().unstack().to_dict(orient="index")
checks["k_counts"] = sc.k.value_counts().sort_index().to_dict()
fails = sc[["n_S1", "n_S2", "n_S3"]].sum()
checks["feeder_share_of_failed_poles"] = (fails / fails.sum()).round(4).to_dict()
checks["feeder_share_of_failed_poles_by_split"] = sc.groupby("split")[["n_S1", "n_S2", "n_S3"]].sum() \
    .div(sc.groupby("split")[["n_S1", "n_S2", "n_S3"]].sum().sum(axis=1), axis=0).round(4).to_dict(orient="index")
checks["pv_targeted_by_split"] = sc.groupby("split").pv_targeted.sum().to_dict()
checks["pv_targeted_have_pv_pole"] = bool(all(any(p in pvset for p in ps) for ps, t in zip(poles_of, sc.pv_targeted) if t))
checks["heldout_in_train_or_val"] = int(sum(any(p in held for p in ps) for ps, s in zip(poles_of, sc.split) if s != "test"))
checks["non_heldout_in_test"] = int(sum(any(p not in held for p in ps) for ps, s in zip(poles_of, sc.split) if s == "test"))
checks["duplicate_failed_sets"] = int(len(sc) - len({frozenset(p) for p in poles_of}))
checks["k_matches_pole_list"] = bool((poles_of.str.len() == sc.k).all())
use = Counter(p for ps, s in zip(poles_of, sc.split) if s != "test" for p in ps)
seen_poles = ex.pole_id[~ex.heldout]
uses = np.array([use.get(p, 0) for p in seen_poles])
checks["train_val_pole_coverage"] = {"poles": len(seen_poles), "never_used": int((uses == 0).sum()),
                                     "uses_min": int(uses.min()), "uses_max": int(uses.max()),
                                     "uses_mean": round(float(uses.mean()), 2)}
use_t = Counter(p for ps, s in zip(poles_of, sc.split) if s == "test" for p in ps)
uses_t = np.array([use_t.get(p, 0) for p in held])
checks["test_pole_coverage"] = {"poles": len(held), "never_used": int((uses_t == 0).sum()),
                                "uses_min": int(uses_t.min()), "uses_max": int(uses_t.max())}
checks["share_cutting_pv_homes_by_split"] = sc.groupby("split").apply(
    lambda d: round(float((d.pv_homes_cut > 0).mean()), 3), include_groups=False).to_dict()
checks["share_cutting_pv_homes_by_k_bin"] = sc.groupby("k_bin").apply(
    lambda d: round(float((d.pv_homes_cut > 0).mean()), 3), include_groups=False).to_dict()
checks["median_base_load_kw_cut_by_k_bin"] = sc.groupby("k_bin").base_load_kw_cut.median().round(1).to_dict()
checks["scenarios_cutting_no_load"] = int((sc.base_load_kw_cut == 0).sum())

exp_counts = {h: split_counts[h] for h in split_counts}
target_fw = np.array([feeder_w[f] for f in FEEDERS])
verdict = {
    "150 scenarios per hour, split exactly as allocated": all(
        checks["per_hour_split"][h] == exp_counts[h] for h in exp_counts),
    "k bins balanced within 1 per split and hour": bool(
        (sc.groupby(["hour_index", "split", "k_bin"]).size().groupby(["hour_index", "split"]).agg(
            lambda x: x.max() - x.min()) <= 1).all()),
    "every k from 1 to 12 present": set(checks["k_counts"]) == set(range(1, 13)),
    "feeder shares within 2 points of 30/40/30": bool(np.all(np.abs(
        np.array([checks["feeder_share_of_failed_poles"][f"n_{f}"] for f in FEEDERS]) - target_fw) < 0.02)),
    "10% PV-targeted per split (exact)": all(
        checks["pv_targeted_by_split"][s] == round(pv_share * checks["per_split"][s]) for s in SPLITS),
    "PV-targeted scenarios contain a PV-exposing pole": checks["pv_targeted_have_pv_pole"],
    "no held-out pole in train or validation": checks["heldout_in_train_or_val"] == 0,
    "test scenarios use only held-out poles": checks["non_heldout_in_test"] == 0,
    "no duplicate failed sets": checks["duplicate_failed_sets"] == 0,
    "every train/val pole used at least once": checks["train_val_pole_coverage"]["never_used"] == 0,
    "every held-out pole used in test": checks["test_pole_coverage"]["never_used"] == 0,
}
checks["verdict"] = verdict
(CHK / "03_scenarios_checks.json").write_text(json.dumps(checks, indent=2, default=str))

summary = sc.groupby("split").agg(scenarios=("scenario_id", "size"), pv_targeted=("pv_targeted", "sum"),
                                  mean_k=("k", "mean"), median_load_kw_cut=("base_load_kw_cut", "median"),
                                  share_cutting_pv=("pv_homes_cut", lambda x: (x > 0).mean())).loc[SPLITS]
summary.round(3).to_csv(CHK / "03_split_summary.csv")
md = ["# Task 3 checks: scenarios", "", "| Check | Result |", "|---|---|"]
md += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in verdict.items()]
md += ["", "## By split", "", "```", summary.round(3).to_string(), "```", "",
       f"- k counts (all splits): {checks['k_counts']}",
       f"- Feeder share of failed poles: {checks['feeder_share_of_failed_poles']}",
       f"- Train/val pole coverage: {checks['train_val_pole_coverage']}",
       f"- Test pole coverage: {checks['test_pole_coverage']}",
       f"- Share of scenarios cutting PV homes, by k bin: {checks['share_cutting_pv_homes_by_k_bin']}",
       f"- Median base load cut off (kW), by k bin: {checks['median_base_load_kw_cut_by_k_bin']}",
       f"- Scenarios cutting off no load: {checks['scenarios_cutting_no_load']}"]
(CHK / "03_scenarios_checks.md").write_text("\n".join(md) + "\n")
for k, v in verdict.items():
    print(f"{'PASS' if v else 'FAIL'}  {k}")

