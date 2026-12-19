"""Evaluate a trained LSTM and save its daily cell states.

Writes to <run_dir>:
    test/model_epochNNN/                       NSE per test basin
    lstm_predictions/<split>_cn_epochNNN.npz   basin, date, z (cell state), sim, obs (mm/day)

Splits: train (training basins, training period); test, calibration and valid (test, training and
validation basins, --start to --end). Days without a full 365-day input window have NaN states.

Usage:
    python evaluate_and_extract.py <run_dir> --splits train test calibration valid
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from neuralhydrology.utils.config import Config
from neuralhydrology.modelzoo import get_model
from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.evaluation.evaluate import start_evaluation

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
NAME = {"test": "test", "calibration": "train", "valid": "valid"}


def fresh_cfg(run):
    """Load a new copy of the run config."""
    cfg = Config(run / "config.yml")
    cfg.update_config({"run_dir": run, "device": str(DEVICE)})
    return cfg


def basins_of(path):
    return [b.strip() for b in open(path) if b.strip()]


def official_evaluation(run, epoch):
    start_evaluation(cfg=fresh_cfg(run), run_dir=run, epoch=epoch, period="test")
    m = pd.read_csv(run / "test" / f"model_epoch{epoch:03d}" / "test_metrics.csv", dtype={"basin": str})
    nse = m.filter(like="NSE").iloc[:, 0]
    print(f"[1] official evaluation: {len(m)} test basins, median NSE {nse.median():.3f} (all basins), "
          f"{(nse > 0).sum()} with NSE > 0 (median {nse[nse > 0].median():.3f})")


def forward_split(run, epoch, model, scaler, split, start, end):
    """Run the model over one split; return its name and arrays."""
    cfg = fresh_cfg(run)
    if split == "train":
        basin_file, period, name = cfg.train_basin_file, "train", "train_basins_trainperiod"
    else:
        basin_file = {"test": cfg.test_basin_file, "calibration": cfg.train_basin_file,
                      "valid": cfg.validation_basin_file}[split]
        cfg.update_config({"test_basin_file": basin_file,
                           "test_start_date": start.strftime("%d/%m/%Y"),
                           "test_end_date": end.strftime("%d/%m/%Y")})
        period, name = "test", f"{NAME[split]}_basins_{start.year}_{end.year}"
    target = cfg.target_variables[0]
    center = float(scaler["xarray_feature_center"][target].values)
    scale = float(scaler["xarray_feature_scale"][target].values)

    out = {k: [] for k in ("basin", "date", "sim", "obs", "z")}
    with torch.no_grad():
        for basin in tqdm(basins_of(basin_file), desc=f"{split} basins"):
            ds = get_dataset(cfg=cfg, is_train=False, period=period, basin=basin, scaler=scaler)
            loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                                num_workers=cfg.num_workers, collate_fn=ds.collate_fn)
            for batch in loader:
                dates = np.asarray(batch["date"])[:, -1]
                for key in batch:
                    if key.startswith("x_d"):
                        batch[key] = {k: v.to(DEVICE) for k, v in batch[key].items()}
                    elif not key.startswith("date"):
                        batch[key] = batch[key].to(DEVICE)
                batch = model.pre_model_hook(batch, is_train=False)
                pred = model(batch)
                out["basin"].append(np.full(len(dates), basin))
                out["date"].append(pd.to_datetime(dates).normalize().values)
                out["sim"].append(pred["y_hat"][:, -1, 0].cpu().numpy() * scale + center)   # not clipped at zero
                out["obs"].append(batch["y"][:, -1, 0].cpu().numpy() * scale + center)
                out["z"].append(pred["c_n"].reshape(len(dates), -1).cpu().numpy().astype(np.float32))
    return name, {k: np.concatenate(v) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--epoch", type=int, default=None, help="default: latest model_epochNNN.pt")
    p.add_argument("--start", default="1980-10-01")
    p.add_argument("--end", default="1999-09-30")
    p.add_argument("--splits", nargs="+", default=["train", "test", "calibration"],
                   choices=["train", "test", "calibration", "valid"])
    p.add_argument("--skip-eval", action="store_true", help="skip step 1 (test_metrics.csv already there)")
    a = p.parse_args()

    run = a.run_dir.resolve()
    epoch = a.epoch or max(int(f.stem.removeprefix("model_epoch")) for f in run.glob("model_epoch*.pt"))
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
    cfg = fresh_cfg(run)
    if cfg.as_dict().get("trainer", {}).get("reconstruction_loss_weight", 0) > 0:
        raise ValueError("run has an inline autoencoder (reconstruction_loss_weight > 0): use the old scripts")
    first = lambda x: x[0] if isinstance(x, (list, tuple)) else x    # one Timestamp, or a list for several periods
    test_start, test_end = pd.Timestamp(first(cfg.test_start_date)), pd.Timestamp(first(cfg.test_end_date))
    print(f"Run {run.name}, epoch {epoch}, device {DEVICE}; test period {test_start.date()}..{test_end.date()}")

    if not a.skip_eval:
        official_evaluation(run, epoch)

    model = get_model(cfg).to(DEVICE)
    model.load_state_dict(torch.load(run / f"model_epoch{epoch:03d}.pt", map_location=DEVICE))
    model.eval()
    scaler = load_scaler(run)
    out_dir = run / "lstm_predictions"
    out_dir.mkdir(exist_ok=True)
    for split in a.splits:
        name, d = forward_split(run, epoch, model, scaler, split, start, end)
        path = out_dir / f"{name}_cn_epoch{epoch:03d}.npz"
        np.savez(path, basin=d["basin"], date=d["date"], z=d["z"], sim=d["sim"], obs=d["obs"])
        nan_days = int(np.isnan(d["z"]).any(axis=1).sum())
        print(f"[2] {split}: {len(np.unique(d['basin']))} basins, {len(d['date']):,} days, {d['z'].shape[1]}D "
              f"({nan_days:,} days with NaN states: window before the first forcing day) -> {path.name}")
        if split == "test" and (start > test_start or end < test_end):
            print(f"    note: --start/--end do not cover the test period {test_start.date()}..{test_end.date()}")
        del d


if __name__ == "__main__":
    main()
