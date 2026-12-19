"""Rolling model performance against the distance of the cell state from the training states.

The Mahalanobis distance is computed for raw states and for states standardised per basin. Test basins
are standardised with their reference years (start_date to ref_end), before the test period. Distance
and normalised NSE are averaged over the same non-overlapping blocks of aggregate_days days.

Outputs: Spearman correlation per basin, and three-panel figures of performance and residuals.

Usage:
    python paper_scripts/perday_roll.py --section perday_roll_k528 [--state-tag cn]
"""

import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.lines as mlines
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent.parent
FONT = 11
NNSE_COLOR, DIST_COLOR, OVERLAY_COLOR = "#E41A1C", "#377EB8", "#FF7F00"
DIST_LABEL = "Normalised Mahalanobis distance"


# Data
def load(run, name, tag, epoch):
    """Load one state file, keeping rows with finite states."""
    d = np.load(run / "lstm_predictions" / f"{name}_{tag}_epoch{epoch:03d}.npz", allow_pickle=True)
    ok = np.isfinite(d["z"]).all(axis=1)
    return (d["basin"][ok].astype(str), pd.to_datetime(d["date"][ok]), d["z"][ok].astype(np.float64),
            d["sim"][ok], d["obs"][ok])


def standardise(z, basin, ref, pooled_var, shrink):
    """Standardise states per basin, shrinking each variance toward the pooled variance."""
    out = np.empty_like(z)
    for b in np.unique(basin):
        i = basin == b
        r = z[i & ref]
        out[i] = (z[i] - r.mean(axis=0)) / np.sqrt((1 - shrink) * r.var(axis=0, ddof=1) + shrink * pooled_var)
    return out


def mahal(x, cov):
    d = x - cov.location_
    return np.sqrt(((d @ cov.precision_) * d).sum(axis=1).clip(0))


def distances(mode, cfg, tr_basin, tr_z, te_basin, te_time, te_z):
    """Daily Mahalanobis distance of the test days to the training states."""
    if mode == "std":
        s = cfg["sigma_shrink"]
        tr_z = standardise(tr_z, tr_basin, np.ones(len(tr_z), bool), tr_z.var(axis=0, ddof=1), s)
        ref = (te_time >= pd.Timestamp(cfg["start_date"])) & (te_time <= pd.Timestamp(cfg["ref_end"]))
        te_z = standardise(te_z, te_basin, ref, tr_z.var(axis=0, ddof=1), s)
    cov = LedoitWolf().fit(tr_z)
    test = (te_time >= pd.Timestamp(cfg["test_start"])) & (te_time <= pd.Timestamp(cfg["end_date"]))
    print(f"  [{mode}] train cloud {len(tr_z):,} days x {tr_z.shape[1]}D; train p99 distance "
          f"{np.percentile(mahal(tr_z, cov), 99):.2f}; LedoitWolf shrinkage {cov.shrinkage_:.2e}")
    return pd.DataFrame({"basin_id": te_basin[test], "time": te_time[test].normalize(),
                         "mahal_dist": mahal(te_z[test], cov)})


# Blocks, NNSE, scoring
def to_blocks(df, cols, days):
    """Average columns per basin over non-overlapping blocks of days."""
    if days == 1:
        return df[["basin_id", "time", *cols]].copy()
    return df.set_index("time").groupby("basin_id")[cols].resample(f"{days}D", origin="epoch").mean().reset_index()


def nnse_blocks(pred, days):
    """Block-averaged normalised NSE per basin."""
    obs_ok = pred.obs.where(pred.obs.notna() & pred.sim.notna())
    var = obs_ok.groupby(pred.basin_id).transform(lambda x: x.var(ddof=0))
    df = pred.assign(nse=(1.0 - (pred.obs - pred.sim) ** 2 / var).where(var >= 1e-12))
    df = to_blocks(df, ["nse"], days)
    df["NNSE"] = 1.0 / (2.0 - df["nse"])
    return df


def basin_spearman(dist_blocks, nnse, nse_map):
    m = nnse.merge(dist_blocks, on=["basin_id", "time"], how="inner").dropna(subset=["NNSE", "mahal_dist"])
    rows = []
    for b, g in m.groupby("basin_id"):
        if nse_map.get(b, np.nan) > 0 and len(g) > 10:
            rho, p = spearmanr(g.NNSE, g.mahal_dist)
            rows.append({"basin_id": b, "NSE": nse_map[b], "n_blocks": len(g), "spearman_rho": rho,
                         "spearman_p": p, "mean_mahal": g.mahal_dist.mean()})
    return pd.DataFrame(rows)


def normalise_per_basin(dist_blocks):
    """Scale distances to [0, 1] with each basin's 1st and 99th percentiles."""
    def f(x):
        p1, p99 = np.nanpercentile(x, [1, 99])
        return x * 0.0 if p99 == p1 else ((x - p1) / (p99 - p1)).clip(0, 1)
    return dist_blocks.assign(mahal_norm=dist_blocks.groupby("basin_id").mahal_dist.transform(f))


# Figures
def panel_axes(fig, axes, basins, labels, x_lim):
    """Axis layout shared by the three-panel figures."""
    for row, (ax, b) in enumerate(zip(axes, basins)):
        ax.text(0.0, 1.02, f"({chr(ord('a') + row)})", transform=ax.transAxes, fontsize=FONT,
                fontweight="bold", va="bottom", ha="left")
        ax.text(0.07, 1.02, labels[b], transform=ax.transAxes, fontsize=FONT, va="bottom", ha="left")
        ax.set_xlim(*x_lim)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(True, linestyle=":", alpha=0.6)
        if row < len(basins) - 1:
            ax.tick_params(axis="x", labelbottom=False, length=4)
        else:
            ax.tick_params(axis="x", labelsize=FONT, rotation=45)
            for t in ax.get_xticklabels():
                t.set_ha("right")
            ax.set_xlabel("Year", fontsize=FONT)
    fig.tight_layout(h_pad=0.6)


def save(fig, stem, out_cfg):
    if out_cfg["embed_fonts"]:
        plt.rcParams["pdf.fonttype"] = plt.rcParams["ps.fonttype"] = 42
    for fmt in out_cfg["formats"]:
        fig.savefig(f"{stem}.{fmt}", dpi=out_cfg["dpi"], bbox_inches="tight")
        print(f"  -> {stem}.{fmt}")
    plt.close(fig)


def plot_three_panel(blocks, basins, labels, stem, out_cfg):
    fig, axes = plt.subplots(len(basins), 1, figsize=(6.5, 0.45 * 6.5 * len(basins)))
    for ax, b in zip(axes, basins):
        s = blocks[blocks.basin_id == b].sort_values("time")
        ax.plot(s.time, s.NNSE, color=NNSE_COLOR, lw=1.1)
        ax.plot(s.time, s.mahal_norm, color=DIST_COLOR, lw=1.1)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        ax.set_ylabel("Value", fontsize=FONT)
        ax.tick_params(axis="y", labelsize=FONT)
    axes[0].legend(handles=[mlines.Line2D([], [], color=NNSE_COLOR, lw=1.1, label="NNSE"),
                            mlines.Line2D([], [], color=DIST_COLOR, lw=1.1, label=DIST_LABEL)],
                   fontsize=FONT, loc="upper right", framealpha=0.85)
    panel_axes(fig, axes, basins, labels, (blocks.time.min(), blocks.time.max()))
    save(fig, stem, out_cfg)


def plot_three_panel_residual(resid, basins, labels, stem, out_cfg):
    fig, axes = plt.subplots(len(basins), 1, figsize=(6.5, 0.45 * 6.5 * len(basins)))
    for ax, b in zip(axes, basins):
        s = resid[resid.basin_id == b].sort_values("time")
        ax.plot(s.time, s.residual, color=DIST_COLOR, lw=1.1)
        ax.set_ylabel("Residual (Obs - Sim)", fontsize=FONT, color=DIST_COLOR)
        ax.tick_params(axis="y", labelsize=FONT, labelcolor=DIST_COLOR)
        ax2 = ax.twinx()
        o = s.dropna(subset=["mahal_norm"])
        ax2.plot(o.time, o.mahal_norm, color=OVERLAY_COLOR, lw=0.9, alpha=0.85)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel(DIST_LABEL, fontsize=FONT, color=OVERLAY_COLOR)
        ax2.tick_params(axis="y", labelsize=FONT, labelcolor=OVERLAY_COLOR)
        ax2.set_xlim(resid.time.min(), resid.time.max())
    axes[0].legend(handles=[mlines.Line2D([], [], color=DIST_COLOR, lw=1.1, label="Residual (Obs - Sim)"),
                            mlines.Line2D([], [], color=OVERLAY_COLOR, lw=1.0, label=DIST_LABEL)],
                   fontsize=FONT, loc="upper right", framealpha=0.85)
    panel_axes(fig, axes, basins, labels, (resid.time.min(), resid.time.max()))
    save(fig, stem, out_cfg)


# Main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--section", required=True)
    p.add_argument("--state-tag", help="overrides the section's state_tag (pca7, pca3, cn, ...)")
    a = p.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))[a.section]
    out_cfg = yaml.safe_load(open(HERE / "plot_config.yaml"))["output"]
    run, epoch, tag = Path(cfg["run"]), cfg["epoch"], a.state_tag or cfg["state_tag"]
    days = cfg["aggregate_days"]
    start, end = pd.Timestamp(cfg["start_date"]), pd.Timestamp(cfg["end_date"])
    test_start = pd.Timestamp(cfg["test_start"])
    basins = [str(b) for b in cfg["basins"]]
    out = run / "paper_figures" / f"perday_roll_{tag}"

    tr_basin, _, tr_z, _, _ = load(run, "train_basins_trainperiod", tag, epoch)
    te_basin, te_time, te_z, te_sim, te_obs = load(run, f"test_basins_{start.year}_{end.year}", tag, epoch)
    print(f"Run {run.name}, epoch {epoch}, {tag} ({tr_z.shape[1]}D): {len(np.unique(tr_basin))} train basins, "
          f"{len(np.unique(te_basin))} test basins")

    test = (te_time >= test_start) & (te_time <= end)
    pred = pd.DataFrame({"basin_id": te_basin[test], "time": te_time[test].normalize(),
                         "obs": te_obs[test], "sim": te_sim[test]})
    nse_map = {b: 1 - ((g.obs - g.sim) ** 2).sum() / ((g.obs - g.obs.mean()) ** 2).sum()
               for b, g in pred.dropna().groupby("basin_id")}
    csv = pd.read_csv(run / "test" / f"model_epoch{epoch:03d}" / "test_metrics.csv", dtype={"basin": str})
    diff = (pd.Series(nse_map) - csv.set_index("basin").NSE).abs()
    print(f"  test-period NSE from npz obs / sim: median {np.median(list(nse_map.values())):.3f}, "
          f"{sum(v > 0 for v in nse_map.values())} basins > 0; max |NSE - test_metrics.csv| {diff.max():.1e}")
    missing = [b for b in basins if b not in nse_map]
    if missing:
        raise SystemExit(f"basins not among the test basins: {missing}")
    labels = {b: f"Basin {b} ({cfg['basins'][b]})  |  NSE = {nse_map[b]:.2f}" if cfg["basins"][b]
              else f"Basin {b}  |  NSE = {nse_map[b]:.2f}" for b in basins}
    nnse = nnse_blocks(pred, days)

    summary = []
    for mode in cfg["modes"]:
        d = out / mode
        d.mkdir(parents=True, exist_ok=True)
        dist_blocks = to_blocks(distances(mode, cfg, tr_basin, tr_z, te_basin, te_time, te_z), ["mahal_dist"], days)
        sp = basin_spearman(dist_blocks, nnse, nse_map)
        sp.to_csv(d / "basin_spearman.csv", index=False)
        summary.append({"state_tag": tag, "mode": mode, "n_basins": len(sp), "median_rho": sp.spearman_rho.median(),
                        "mean_rho": sp.spearman_rho.mean(), "share_rho_negative": (sp.spearman_rho < 0).mean(),
                        "share_sig_negative": ((sp.spearman_rho < 0) & (sp.spearman_p < 0.05)).mean(),
                        "rho_meanmahal_vs_NSE": spearmanr(sp.mean_mahal, sp.NSE)[0]})

        sel = normalise_per_basin(dist_blocks[dist_blocks.basin_id.isin(basins)])
        blocks = nnse[nnse.basin_id.isin(basins)].merge(sel, on=["basin_id", "time"], how="inner")
        blocks.to_csv(d / "blocks_selected.csv", index=False)
        plot_three_panel(blocks, basins, labels, d / "three_panel", out_cfg)

        resid = pred[pred.basin_id.isin(basins)].copy()
        resid["residual"] = resid.obs - resid.sim
        resid["block"] = resid.time.dt.floor(f"{days}D")         # same epoch-anchored blocks as to_blocks
        resid = resid.merge(sel.rename(columns={"time": "block"})[["basin_id", "block", "mahal_norm"]],
                            on=["basin_id", "block"], how="left").drop(columns="block")
        resid.to_csv(d / "residuals_selected.csv", index=False)
        plot_three_panel_residual(resid, basins, labels, d / "three_panel_residual", out_cfg)

    summary = pd.DataFrame(summary)
    summary.to_csv(out / "spearman_summary.csv", index=False)
    print(f"\nBlock NNSE vs block Mahalanobis distance, test basins with NSE > 0:\n{summary.round(3).to_string(index=False)}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
