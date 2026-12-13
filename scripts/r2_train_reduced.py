import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import ENSGraphDataset  # noqa: E402
from src.models import build_model, n_params  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
DS, RD = CFG["dataset"], CFG["reduced"]
TR = {**CFG["training"], **(RD.get("training") or {})}     # reduced.training overrides training
STORE = ROOT / RD["store_file"]                 # default store (reduced graph); an experiment may set store_file
RUNS = ROOT / RD["runs_dir"]
DEVICE = torch.device("cuda" if TR["device"] == "auto" and torch.cuda.is_available() else
                      "cpu" if TR["device"] == "auto" else TR["device"])
W = torch.tensor(TR["target_weights"][:len(DS["targets"])], dtype=torch.float32, device=DEVICE)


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


def loss_fn(pred, y):
    """Weighted mean squared error of the log1p targets (ENS weight 1, PV served weight 0.5)."""
    return (((pred - y) ** 2).mean(0) * W).sum()


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out, ys, meta = [], [], []
    for b in loader:
        b = b.to(DEVICE)
        out.append(model(b).cpu())
        ys.append(b.y.cpu())
        meta += list(zip(b.sample_id, b.scenario_id, b.k.tolist(), b.k_bin, b.start_hour_utc.tolist()))
    return torch.cat(out), torch.cat(ys), meta


def epoch_subset(ds, rng, per_scn):
    """Indices for one epoch: `per_scn` random PV blocks per scenario (all samples if per_scn is None)."""
    if per_scn is None:
        return np.arange(len(ds))
    df = pd.DataFrame({"i": np.arange(len(ds)), "s": ds.s["scenario_id"]})
    return df.groupby("s").i.apply(lambda x: rng.choice(x.to_numpy(), min(per_scn, len(x)), replace=False)) \
             .explode().astype(int).to_numpy()


def lr_factor(step, total, warmup, lr0, lr_min, schedule):
    """Learning-rate multiplier at optimizer step `step`: linear warm-up, then cosine decay to lr_min."""
    if schedule != "cosine":
        return 1.0
    if step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return (lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * t))) / lr0


class EMA:
    """Exponential moving average of the weights (decay ramps up from 0 so early averages are not stale)."""

    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.state[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.state[k].copy_(v)


def model_config(spec):
    """Copy of the config with this experiment's number of layers."""
    cfg = copy.deepcopy(CFG)
    cfg["model"]["num_layers"] = spec.get("num_layers", cfg["model"]["num_layers"])
    return cfg


def store_of(spec):
    """Store of an experiment: its own store_file (e.g. the original graph) or the reduced store."""
    return ROOT / spec.get("store_file", RD["store_file"])


def train_one(exp, seed, max_epochs=None, tag="", overwrite=False):
    spec = RD["experiments"][exp]
    store = store_of(spec)
    if not store.exists():
        raise SystemExit(f"{store} not found")
    run = RUNS / f"{exp}_s{seed}{tag}"
    if (run / "model.pt").exists() and not overwrite:
        print(f"[{run.name}] already trained; skipped (use --overwrite to retrain, or --tag to keep both)")
        return None
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    opts = dict(use_deenergized_flag=spec["use_deenergized_flag"], use_edges=spec["use_edges"],
                targets=DS["targets"])
    train, val = ENSGraphDataset(store, split="train", **opts), ENSGraphDataset(store, split="val", **opts)
    val_loader = DataLoader(val, batch_size=TR["batch_size"])
    cfg = model_config(spec)
    model = build_model(spec["model"], train.num_node_features, train.num_edge_features, cfg,
                        out_dim=len(DS["targets"]), use_flag=spec["use_deenergized_flag"]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=TR["learning_rate"], weight_decay=TR["weight_decay"])
    max_epochs = max_epochs or TR["max_epochs"]
    recipe = dict(learning_rate=TR["learning_rate"], lr_schedule=TR.get("lr_schedule", "constant"),
                  warmup_epochs=TR.get("warmup_epochs", 0), lr_min=TR.get("lr_min", TR["learning_rate"]),
                  grad_clip_norm=TR.get("grad_clip_norm"), ema_decay=TR.get("ema_decay"),
                  early_stopping_patience=TR["early_stopping_patience"], max_epochs=max_epochs)
    steps_per_epoch = math.ceil(len(epoch_subset(train, np.random.default_rng(0), TR["pv_blocks_per_scenario_per_epoch"]))
                                / TR["batch_size"])
    total_steps = steps_per_epoch * max_epochs
    warmup_steps = min(recipe["warmup_epochs"] * steps_per_epoch, total_steps // 5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: lr_factor(
        st, total_steps, warmup_steps, recipe["learning_rate"], recipe["lr_min"], recipe["lr_schedule"]))
    ema = EMA(model, recipe["ema_decay"]) if recipe["ema_decay"] else None
    eval_model = copy.deepcopy(model) if ema else model
    print(f"[{exp} s{seed}] {cfg['model']['num_layers']} layers, {n_params(model):,} parameters, "
          f"{train.n} nodes per graph, {len(train)} train / {len(val)} val samples, up to {max_epochs} epochs, {DEVICE}")
    print(f"  recipe: lr {recipe['learning_rate']:g} ({recipe['lr_schedule']}"
          + (f", {recipe['warmup_epochs']} warm-up epochs, down to {recipe['lr_min']:g}" if recipe["lr_schedule"] == "cosine" else "")
          + f"), grad clip {recipe['grad_clip_norm']}, EMA {recipe['ema_decay']}, patience {recipe['early_stopping_patience']}")

    hist, val_hist = [], []
    best, best_state, wait = np.inf, None, 0
    for ep in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        idx = epoch_subset(train, rng, TR["pv_blocks_per_scenario_per_epoch"])
        loader = DataLoader(torch.utils.data.Subset(train, idx), batch_size=TR["batch_size"], shuffle=True,
                            generator=torch.Generator().manual_seed(seed * 1000 + ep))
        tot, n = 0.0, 0
        for b in loader:
            b = b.to(DEVICE)
            loss = loss_fn(model(b), b.y)
            opt.zero_grad()
            loss.backward()
            if recipe["grad_clip_norm"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["grad_clip_norm"])
            opt.step()
            sched.step()
            if ema:
                ema.update(model)
            tot += loss.item() * b.num_graphs
            n += b.num_graphs

        if ema:
            eval_model.load_state_dict(ema.state)
        pv, yv, _ = predict(eval_model, val_loader)
        vloss = loss_fn(pv.to(DEVICE), yv.to(DEVICE)).item()
        mae = (torch.expm1(pv) - torch.expm1(yv)).abs().mean(0).tolist()
        val_hist.append(torch.expm1(pv[:, 0]).numpy().astype(np.float32))
        row = dict(epoch=ep, train_loss=tot / n, val_loss=vloss, val_mae_ens_kwh=mae[0],
                   val_mae_pv_kwh=mae[1] if len(mae) > 1 else np.nan, lr=opt.param_groups[0]["lr"],
                   seconds=time.time() - t0)
        hist.append(row)
        pd.DataFrame(hist).to_csv(run / "history.csv", index=False)

        flag = ""
        if vloss < best - 1e-6:
            best, wait, flag = vloss, 0, " *"
            best_state = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            torch.save({"state_dict": best_state, "exp": exp, "seed": seed, "spec": spec, "epoch": ep, "recipe": recipe,
                        "in_dim": train.num_node_features, "edge_dim": train.num_edge_features,
                        "targets": DS["targets"], "config": cfg, "store": str(spec.get("store_file", RD["store_file"]))}, run / "model.pt")
        else:
            wait += 1
        print(f"  epoch {ep:3d}  train {row['train_loss']:.4f}  val {vloss:.4f}  "
              f"val MAE ENS {mae[0]:7.1f} kWh  ({row['seconds']:.0f} s){flag}", flush=True)
        if wait >= recipe["early_stopping_patience"]:
            print(f"  early stop: no validation improvement for {wait} epochs")
            break

    eval_model.load_state_dict(best_state)
    pv, yv, meta = predict(eval_model, val_loader)
    pred, true = torch.expm1(pv).numpy(), torch.expm1(yv).numpy()
    vp = pd.DataFrame(meta, columns=["sample_id", "scenario_id", "k", "k_bin", "start_hour_utc"])
    for j, t in enumerate(DS["targets"]):
        vp[f"{t}_true"], vp[f"{t}_pred"] = true[:, j], pred[:, j]
    vp.to_csv(run / "val_predictions.csv", index=False)

    h = pd.DataFrame(hist)
    best_epoch = int(h.val_loss.idxmin() + 1)
    np.savez_compressed(run / "val_history.npz", ens_pred_kwh=np.stack(val_hist),
                        ens_true_kwh=true[:, 0].astype(np.float32), sample_id=vp.sample_id.to_numpy(),
                        scenario_id=vp.scenario_id.to_numpy(), epoch=np.arange(1, len(val_hist) + 1),
                        best_epoch=best_epoch)
    e = vp[f"{DS['targets'][0]}_pred"] - vp[f"{DS['targets'][0]}_true"]
    summ = dict(exp=exp, seed=seed, model=spec["model"], num_layers=cfg["model"]["num_layers"],
                use_deenergized_flag=spec["use_deenergized_flag"], use_edges=spec["use_edges"],
                graph="reduced" if store == STORE else "original", nodes=train.n, params=n_params(model), max_epochs=max_epochs, epochs_run=len(h),
                best_epoch=best_epoch, best_val_loss=float(h.val_loss.min()),
                val_mae_ens_kwh=float(e.abs().mean()), val_rmse_ens_kwh=float(np.sqrt((e ** 2).mean())),
                val_bias_ens_kwh=float(e.mean()),
                val_mae_pv_kwh=float((vp.iloc[:, -1] - vp.iloc[:, -2]).abs().mean()) if len(DS["targets"]) > 1
                else None, minutes=float(h.seconds.sum() / 60), device=str(DEVICE), run=run.name, recipe=recipe)
    (run / "summary.json").write_text(json.dumps(summ, indent=2))
    note = "  (best epoch = last epoch: consider more epochs)" if best_epoch == max_epochs else ""
    print(f"[{exp} s{seed}] best epoch {best_epoch} of {len(h)}: val MAE {summ['val_mae_ens_kwh']:.1f} kWh, "
          f"RMSE {summ['val_rmse_ens_kwh']:.1f} kWh, bias {summ['val_bias_ens_kwh']:+.1f} kWh{note}")
    return summ


def collect():
    rows = [{k: v for k, v in json.loads(p.read_text()).items() if k != "recipe"}
            for p in sorted(RUNS.glob("*_s*/summary.json"))]
    if rows:
        pd.DataFrame(rows).to_csv(RUNS / "summary.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(RD["experiments"]))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. _v2, to keep earlier runs")
    ap.add_argument("--overwrite", action="store_true", help="retrain even if the run folder has a model")
    a = ap.parse_args()
    protect_original_results()
    exps = [a.exp] if a.exp else list(RD["experiments"])
    for ex in exps:
        if not store_of(RD["experiments"][ex]).exists():
            raise SystemExit(f"{store_of(RD['experiments'][ex])} not found (reduced store: run r1_build_reduced_dataset.py)")
    seeds = [a.seed] if a.seed is not None else TR["seeds"]
    for ex in exps:
        for sd in seeds:
            train_one(ex, sd, a.max_epochs, a.tag, a.overwrite)
            collect()