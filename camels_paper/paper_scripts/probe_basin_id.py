"""How strongly do the LSTM cell states encode basin identity?

1. Linear and MLP probes predict the basin from a daily state. They are fitted on the validation
   period and scored on the test period (top-1 and top-5 accuracy).
2. State variance and distances are compared within and between basins.

Outputs: probe accuracies (overall and per basin), within/between-basin table and accuracy figure.

Usage:
    python paper_scripts/probe_basin_id.py --section probe_basin_id_paper_k528
"""

import re
import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
STATE_LABEL = {"cn": "c_n", "pca7": "PCA-7", "pca3": "PCA-3"}


# Data
def load(run, name, tag, epoch, start=None):
    """Load one state file, keeping rows with finite states."""
    d = np.load(run / "lstm_predictions" / f"{name}_{tag}_epoch{epoch:03d}.npz", allow_pickle=True)
    z, basin, date = d["z"], d["basin"].astype(str), pd.to_datetime(d["date"])
    ok = np.isfinite(z).all(axis=1)
    if start is not None:
        ok &= date >= pd.Timestamp(start)
    return basin[ok], date[ok], z[ok].astype(np.float32)


def nh_period(run, name):
    """Start and end date of a period in the run config."""
    txt = (run / "config.yml").read_text()
    get = lambda k: pd.to_datetime(re.search(rf"^{name}_{k}_date: (\S+)", txt, re.M).group(1), dayfirst=True)
    return get("start"), get("end")


# Within- vs between-basin spread
def within_between(z, basin):
    """Within- and between-basin variance and distances."""
    ids = np.unique(basin)
    n = np.empty(len(ids))
    mu = np.empty((len(ids), z.shape[1]))
    within_b = np.empty_like(mu)                                     # per basin and dimension
    for k, b in enumerate(ids):
        x = z[basin == b].astype(np.float64)
        n[k], mu[k], within_b[k] = len(x), x.mean(axis=0), x.var(axis=0)
    grand = (n[:, None] * mu).sum(axis=0) / n.sum()
    between = (n[:, None] * (mu - grand) ** 2).sum(axis=0) / n.sum()
    within = (n[:, None] * within_b).sum(axis=0) / n.sum()
    share = between / (between + within)
    d_between, d_within = np.median(pdist(mu)), np.median(np.sqrt(within_b.sum(axis=1)))
    return {"n_basins": len(ids), "n_days": int(n.sum()), "dims": z.shape[1],
            "between_var": between.sum(), "within_var": within.sum(),
            "between_share": between.sum() / (between + within).sum(),
            "per_dim_share_median": np.median(share), "dims_between_gt_within": int((share > 0.5).sum()),
            "between_basin_distance": d_between, "within_basin_distance": d_within,
            "distance_ratio": d_between / d_within}


# Probes
def make_probe(kind, dim, n_classes, hidden):
    if kind == "linear":
        return nn.Linear(dim, n_classes)
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def fit_and_predict(kind, x_fit, y_fit, x_eval, n_classes, cfg):
    """Train a probe and return its outputs for the test days."""
    mean, std = x_fit.mean(axis=0), x_fit.std(axis=0) + 1e-6
    to_tensor = lambda x: torch.tensor((x - mean) / std, dtype=torch.float32, device=DEVICE)
    xf, xe = to_tensor(x_fit), to_tensor(x_eval)
    yf = torch.tensor(y_fit, dtype=torch.long, device=DEVICE)
    torch.manual_seed(cfg["seed"])
    probe = make_probe(kind, xf.shape[1], n_classes, cfg["mlp_hidden"]).to(DEVICE)
    opt = torch.optim.Adam(probe.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(cfg["epochs"]):
        for idx in torch.randperm(len(xf), device=DEVICE).split(cfg["batch_size"]):
            opt.zero_grad()
            loss_fn(probe(xf[idx]), yf[idx]).backward()
            opt.step()
    with torch.no_grad():
        return torch.cat([probe(b) for b in xe.split(65536)]).cpu()


def top_k_hits(logits, y):
    top5 = logits.topk(5, dim=1).indices
    y = torch.tensor(y)[:, None]
    return (top5[:, :1] == y).any(dim=1).numpy(), (top5 == y).any(dim=1).numpy()


# Figure
def plot_accuracy(res, stem, out_cfg):
    if out_cfg["embed_fonts"]:
        plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["font.size"] = 12
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(res))
    ax.bar(x, res.top1, 0.6, color="steelblue", label="Top-1")
    ax.scatter(x, res.top5, color="black", marker="_", s=400, zorder=3, label="Top-5")
    ax.axhline(res.chance.iloc[0], color="black", ls="--", lw=1, label="Chance")
    ax.set_xticks(x, [f"{STATE_LABEL.get(s, s)}\n{p}" for s, p in zip(res.state, res.probe)])
    ax.set(ylabel="Accuracy", ylim=(0, 1))
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(framealpha=0.85)
    for fmt in out_cfg["formats"]:
        fig.savefig(f"{stem}.{fmt}", dpi=out_cfg["dpi"], bbox_inches="tight")
        print(f"  -> {stem}.{fmt}")
    plt.close(fig)


# Main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--section", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))[a.section]
    out_cfg = yaml.safe_load(open(HERE / "plot_config.yaml"))["output"]
    run, epoch = Path(cfg["run"]), cfg["epoch"]
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (v0, v1), (t0, t1) = nh_period(run, "validation"), nh_period(run, "test")
    print(f"Run {run.name}, epoch {epoch} | probe fit = validation period {v0:%Y-%m-%d} .. {v1:%Y-%m-%d}, "
          f"score = test period {t0:%Y-%m-%d} .. {t1:%Y-%m-%d} | device {DEVICE}")

    rows, per_basin, spread = [], [], []
    for tag in cfg["states"]:
        basin, date, z = load(run, f"test_basins_{cfg['test_file_years']}", tag, epoch)
        ids = np.unique(basin)
        y = np.searchsorted(ids, basin)
        fit, score = (date >= v0) & (date <= v1), (date >= t0) & (date <= t1)
        print(f"\n{tag} ({z.shape[1]}D): {len(ids)} test basins; fit {fit.sum():,} days "
              f"({date[fit].min():%Y-%m-%d} .. {date[fit].max():%Y-%m-%d}), score {score.sum():,} days "
              f"({date[score].min():%Y-%m-%d} .. {date[score].max():%Y-%m-%d})")

        for kind in cfg["probes"]:
            hit1, hit5 = top_k_hits(fit_and_predict(kind, z[fit], y[fit], z[score], len(ids), cfg), y[score])
            rows.append({"state": tag, "probe": kind, "dims": z.shape[1], "n_basins": len(ids),
                         "n_fit": int(fit.sum()), "n_score": int(score.sum()), "top1": hit1.mean(),
                         "top5": hit5.mean(), "chance": 1 / len(ids)})
            print(f"  probe {kind:6s}: top-1 {hit1.mean():.3f}  top-5 {hit5.mean():.3f}  (chance {1 / len(ids):.4f})")
            acc = pd.Series(hit1).groupby(y[score]).mean()
            per_basin.append(pd.DataFrame({"state": tag, "probe": kind, "basin_id": ids[acc.index], "top1": acc.values}))

        sets = {"test basins x test period": (basin[score], z[score])}
        del z
        tb, _, tz = load(run, "train_basins_trainperiod", tag, epoch)
        sets["train basins x train period"] = (tb, tz)
        for name, (b, x) in sets.items():
            spread.append({"state": tag, "set": name, **within_between(x, b)})
            s = spread[-1]
            print(f"  {name}: between share {s['between_share']:.1%} ({s['dims_between_gt_within']}/{s['dims']} dims "
                  f"between > within); basin distance between {s['between_basin_distance']:.3g}, within "
                  f"{s['within_basin_distance']:.3g}, ratio {s['distance_ratio']:.2f}")
        del sets, tz

    res = pd.DataFrame(rows)
    res.to_csv(out / "probe_results.csv", index=False)
    pd.concat(per_basin).to_csv(out / "probe_per_basin.csv", index=False)
    pd.DataFrame(spread).to_csv(out / "within_between.csv", index=False)
    plot_accuracy(res, out / "probe_accuracy", out_cfg)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
