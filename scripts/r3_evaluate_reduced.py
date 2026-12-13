"""Reduced-graph experiment, step 3: evaluate the reduced-graph models on the test split, and run the risk analysis.

Same evaluation as scripts/07_evaluate.py, on the reduced store (data/processed_reduced/reduced_store.npz) and the
runs in results/reduced/runs. For every run it loads the best weights (model.pt) and computes:
  - the training loss (weighted MSE of log1p targets) on the train, validation and test splits;
  - test ENS errors in kWh: MAE, RMSE, bias, R^2, median relative error, share within +-10% and +-20%;
  - the same by k bin and by failure start time, plus the PV-served errors;
  - the test scenarios that cut off the New Neighborhood, sample by sample.
For the risk run (reduced.risk_run) it also predicts every test scenario under the 100 generated (diffusion) PV
futures and the 30 Dec 2021 reference block, and compares with data/labels/risk_labels.npz.

The test split uses only held-out poles.

Usage (from the repository root):
    python scripts/r3_evaluate_reduced.py
    python scripts/r3_evaluate_reduced.py --runs gine4_merged_s0
    python scripts/r3_evaluate_reduced.py --no-risk

Outputs (results/reduced/eval/): metrics.csv, metrics_by_k_bin.csv, metrics_by_hour.csv, nn_test_samples.csv,
<run>/test_predictions.csv, risk_<run>.csv and .npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.data import Batch, Data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import N_STATIC, N_STEP, ENSGraphDataset  # noqa: E402
from src.models import build_model  # noqa: E402
from src.outage import OutageTracer  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
P_, DS, TR, EV, PR = CFG["paths"], CFG["dataset"], CFG["training"], CFG["evaluation"], CFG["profiles"]
RD = CFG["reduced"]
STORE = ROOT / RD["store_file"]                 # reduced-graph store
RUNS, EVAL = ROOT / RD["runs_dir"], ROOT / RD["eval_dir"]
EVAL.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if TR["device"] == "auto" and torch.cuda.is_available() else
                      "cpu" if TR["device"] == "auto" else TR["device"])
FLOOR = float(EV["rel_error_floor_kwh"])
WITHIN = list(EV["within_pct"])
PV_COLS = slice(N_STATIC + N_STEP, N_STATIC + 2 * N_STEP)          # available-PV columns of x
MST = {19: "12:00", 20: "13:00", 21: "14:00", 22: "15:00", 23: "16:00", 0: "17:00", 1: "18:00"}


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


def load_run(run_dir):
    ck = torch.load(run_dir / "model.pt", map_location=DEVICE, weights_only=False)
    spec = ck["spec"]
    model = build_model(spec["model"], ck["in_dim"], ck["edge_dim"], ck["config"], out_dim=len(ck["targets"]),
                        use_flag=spec["use_deenergized_flag"]).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def weights(targets):
    return torch.tensor(TR["target_weights"][:len(targets)], dtype=torch.float32)


@torch.no_grad()
def predict(model, loader):
    out, ys, meta = [], [], []
    for b in loader:
        b = b.to(DEVICE)
        out.append(model(b).cpu())
        ys.append(b.y.cpu())
        meta += list(zip(b.sample_id, b.scenario_id, b.split, b.k.tolist(), b.k_bin, b.start_hour_utc.tolist()))
    return torch.cat(out), torch.cat(ys), meta


def ens_metrics(true, pred):
    e = pred - true
    rel = np.abs(e) / np.maximum(true, FLOOR) * 100
    ss_tot = ((true - true.mean()) ** 2).sum()
    m = dict(n=len(true), mae_kwh=np.abs(e).mean(), rmse_kwh=np.sqrt((e ** 2).mean()), bias_kwh=e.mean(),
             r2=1 - (e ** 2).sum() / ss_tot if ss_tot > 0 else np.nan, median_rel_err_pct=np.median(rel))
    for w in WITHIN:
        m[f"within_{w}pct"] = (rel <= w).mean() * 100
    return m


def nn_scenarios():
    """Scenario ids that cut off the New Neighborhood (empty set if the audit file is missing)."""
    f = ROOT / P_["raw_dir"] / "nn/new_neighborhood_audit.csv"
    if not f.exists():
        return set()
    bi = pd.read_csv(ROOT / P_["static_dir"] / "bus_index.csv")
    idx_of = dict(zip(bi.bus, bi.idx))
    nn_idx = np.array([idx_of[b] for b in pd.read_csv(f).bus])
    tr = OutageTracer(ROOT / P_["static_dir"])
    sc = pd.read_csv(ROOT / P_["scenarios_dir"] / "scenarios.csv")
    return {r.scenario_id for r in sc.itertuples() if tr.dead_mask(r.failed_poles.split(";"))[nn_idx].any()}


def evaluate(run_dir, nn_ids, splits):
    model, ck = load_run(run_dir)
    spec, targets = ck["spec"], ck["targets"]
    opts = dict(use_deenergized_flag=spec["use_deenergized_flag"], use_edges=spec["use_edges"], targets=targets,
                hide_flag_on=spec.get("hide_flag_on"), static_dir=ROOT / P_["static_dir"])
    W = weights(targets)
    rows, test_df = [], None
    for split in splits:
        ds = ENSGraphDataset(STORE, split=split, **opts)
        p, y, meta = predict(model, DataLoader(ds, batch_size=TR["batch_size"]))
        loss = float((((p - y) ** 2).mean(0) * W).sum())
        pk, yk = torch.expm1(p).numpy(), torch.expm1(y).numpy()
        row = dict(run=run_dir.name, exp=ck["exp"], split=split, loss=loss, best_epoch=ck["epoch"],
                   **ens_metrics(yk[:, 0], pk[:, 0]))
        if len(targets) > 1:
            pe = pk[:, 1] - yk[:, 1]
            row.update(pv_mae_kwh=np.abs(pe).mean(), pv_rmse_kwh=np.sqrt((pe ** 2).mean()),
                       pv_true_mean_kwh=yk[:, 1].mean())
        rows.append(row)
        if split == "test":
            test_df = pd.DataFrame(meta, columns=["sample_id", "scenario_id", "split", "k", "k_bin",
                                                  "start_hour_utc"])
            for j, t in enumerate(targets):
                test_df[f"{t}_true"], test_df[f"{t}_pred"] = yk[:, j], pk[:, j]
            test_df["cuts_nn"] = test_df.scenario_id.isin(nn_ids)
            out = EVAL / run_dir.name
            out.mkdir(exist_ok=True)
            test_df.to_csv(out / "test_predictions.csv", index=False)
    return rows, test_df, model, ck


@torch.no_grad()
def risk(model, ck, run_name):
    """Predict each test scenario under every diffusion PV future of its start hour and the reference block."""
    spec = ck["spec"]
    ds = ENSGraphDataset(STORE, split="test", use_deenergized_flag=spec["use_deenergized_flag"],
                         use_edges=spec["use_edges"], targets=ck["targets"], hide_flag_on=spec.get("hide_flag_on"),
                         static_dir=ROOT / P_["static_dir"])
    z = np.load(ROOT / P_["pv_load_dir"] / PR["pv_risk_file"], allow_pickle=True)
    DX = z["X"].astype(np.float32) / ds.kw_scale
    if list(z["sites"]) != list(np.load(ROOT / P_["pv_load_dir"] / PR["pv_train_file"], allow_pickle=True)["sites"]):
        raise ValueError("site order differs between the PV files")
    H = np.load(ROOT / P_["pv_load_dir"] / PR["pv_train_file"], allow_pickle=True)["X"].astype(np.float32) / ds.kw_scale
    hm = pd.read_csv(ROOT / P_["pv_load_dir"] / "pv_realizations_historical_meta.csv")
    rl = np.load(ROOT / P_["labels_dir"] / "risk_labels.npz", allow_pickle=True)
    row_of = {s: i for i, s in enumerate(rl["scenario_id"])}
    ok = ds.site_bus >= 0
    sites, buses = np.flatnonzero(ok), ds.site_bus[ok]

    def with_pv(d, block):
        pv = np.zeros((ds.n, N_STEP), np.float32)
        pv[buses] = block[:, sites].T
        x = d.x.clone()
        x[:, PV_COLS] = torch.from_numpy(pv)
        return Data(x=x, edge_index=d.edge_index, edge_attr=d.edge_attr, num_nodes=ds.n)

    first = pd.Series(np.arange(len(ds))).groupby(ds.s["scenario_id"]).first()   # one sample per scenario
    rows, true_all, pred_all, scn = [], [], [], []
    qs = EV["risk_quantiles"]
    for sid, i in first.items():
        d = ds[int(i)]
        h = int(ds.s["start_hour_utc"][i])
        r = row_of[sid]
        ids = rl["diffusion_block_id"][r]
        ids = ids[ids >= 0]
        true = rl["ens_diffusion_kwh"][r][: len(ids)]
        graphs = [with_pv(d, DX[b]) for b in ids]
        bref = int(hm.index[(hm.is_reference) & (hm.start_hour_utc == h)][0])
        graphs.append(with_pv(d, H[bref]))
        pred = []
        for c in range(0, len(graphs), TR["batch_size"]):
            pred.append(torch.expm1(model(Batch.from_data_list(graphs[c:c + TR["batch_size"]]).to(DEVICE))[:, 0]).cpu())
        pred = torch.cat(pred).numpy()
        pred_ref, pred = pred[-1], pred[:-1]
        row = dict(scenario_id=sid, start_hour_utc=h, k=int(ds.s["k"][i]), n_futures=len(ids),
                   ens_nopv_kwh=float(rl["ens_nopv_kwh"][r]), true_mean=true.mean(), pred_mean=pred.mean(),
                   true_spread=true.max() - true.min(), pred_spread=pred.max() - pred.min(),
                   true_ref=float(rl["ens_reference_kwh"][r]), pred_ref=float(pred_ref))
        for q in qs:
            row[f"true_q{int(q * 100):02d}"] = np.quantile(true, q)
            row[f"pred_q{int(q * 100):02d}"] = np.quantile(pred, q)
        rows.append(row)
        true_all.append(np.pad(true, (0, 100 - len(true)), constant_values=np.nan))
        pred_all.append(np.pad(pred, (0, 100 - len(pred)), constant_values=np.nan))
        scn.append(sid)
    rdf = pd.DataFrame(rows)
    rdf.to_csv(EVAL / f"risk_{run_name}.csv", index=False)
    np.savez_compressed(EVAL / f"risk_{run_name}.npz", scenario_id=np.array(scn), true_kwh=np.array(true_all),
                        pred_kwh=np.array(pred_all))
    return rdf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", help="run folders to evaluate (default: all finished runs)")
    ap.add_argument("--no-risk", action="store_true")
    ap.add_argument("--splits", default="train,val,test", help="splits for the loss table (test is required)")
    a = ap.parse_args()
    run_dirs = [RUNS / r for r in a.runs] if a.runs else sorted(p for p in RUNS.glob("*_s*") if (p / "model.pt").exists())
    splits = [s for s in a.splits.split(",") if s]
    if "test" not in splits:
        splits.append("test")
    nn_ids = nn_scenarios()

    all_rows, by_k, by_h, nn_rows, models = [], [], [], [], {}
    for rd in run_dirs:
        print(f"[{rd.name}] evaluating on {', '.join(splits)} ...", flush=True)
        rows, tdf, model, ck = evaluate(rd, nn_ids, splits)
        all_rows += rows
        models[rd.name] = (model, ck)
        t = ck["targets"][0]
        KB = CFG["outages"]["k_bins"]                 # rebuild the bin from k (robust to spreadsheet edits)
        tdf["k_bin"] = pd.cut(tdf.k, [KB[0][0] - 0.5] + [hi + 0.5 for _, hi in KB],
                              labels=[f"{lo}-{hi}" for lo, hi in KB]).astype(str)
        for kb, g in tdf.groupby("k_bin"):
            by_k.append(dict(run=rd.name, exp=ck["exp"], k_bin=kb, **ens_metrics(g[f"{t}_true"].to_numpy(),
                                                                                  g[f"{t}_pred"].to_numpy())))
        for h, g in tdf.groupby("start_hour_utc"):
            by_h.append(dict(run=rd.name, exp=ck["exp"], start_hour_utc=h, start_mst=MST.get(h, str(h)),
                             **ens_metrics(g[f"{t}_true"].to_numpy(), g[f"{t}_pred"].to_numpy())))
        nn_rows.append(tdf[tdf.cuts_nn].assign(run=rd.name))
        te = [r for r in rows if r["split"] == "test"][0]
        print(f"[{rd.name}] test loss {te['loss']:.4f} | ENS MAE {te['mae_kwh']:.1f} kWh, RMSE {te['rmse_kwh']:.1f}, "
              f"bias {te['bias_kwh']:+.1f}, R2 {te['r2']:.4f}, median rel. error {te['median_rel_err_pct']:.1f}%, "
              f"within 20% {te['within_20pct']:.0f}%")

    def write_merged(df, name):
        """Replace this call's runs in an existing table, keep the rows of runs not evaluated now."""
        f = EVAL / name
        if f.exists():
            old = pd.read_csv(f)
            df = pd.concat([old[~old.run.isin(df.run.unique())], df], ignore_index=True)
        df.to_csv(f, index=False)

    write_merged(pd.DataFrame(all_rows), "metrics.csv")
    write_merged(pd.DataFrame(by_k), "metrics_by_k_bin.csv")
    write_merged(pd.DataFrame(by_h).sort_values(["run", "start_hour_utc"],
                                                key=lambda c: (c - 19) % 24 if c.name == "start_hour_utc" else c),
                 "metrics_by_hour.csv")
    write_merged(pd.concat(nn_rows), "nn_test_samples.csv")

    if not a.no_risk:
        rr = RD["risk_run"]
        if rr not in models:
            if (RUNS / rr / "model.pt").exists():
                models[rr] = load_run(RUNS / rr)
            else:
                print(f"skip risk: run {rr} not found")
                rr = None
        if rr:
            print(f"[{rr}] risk analysis on the diffusion PV futures ...", flush=True)
            rdf = risk(*models[rr], rr)
            day = rdf[rdf.n_futures > 1]
            print(f"[{rr}] {len(rdf)} test scenarios ({len(day)} daytime): mean ENS over futures, MAE "
                  f"{(day.pred_mean - day.true_mean).abs().mean():.1f} kWh; median true spread "
                  f"{day.true_spread.median():.1f} kWh, median predicted spread {day.pred_spread.median():.1f} kWh; "
                  f"30 Dec reference block MAE {(rdf.pred_ref - rdf.true_ref).abs().mean():.1f} kWh")
    print(f"results in {EVAL}")