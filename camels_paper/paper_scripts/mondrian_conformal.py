"""Conformal baseline for the prediction intervals, without a learned quantile model.

Calibration days are split into equal-count bins of simulated flow or of state distance. Each bin gets
its own split-conformal quantiles of the relative residual (obs - sim) / (sim + floor). The split
variants calibrate days inside and beyond split_sigma separately.

Run quantile_bands.py first: it supplies the calibration days and the test days to score.

Outputs: scores.csv (with the compared quantile_bands.py intervals), bin quantiles, daily intervals and
a figure of the fitted bins.

Usage:
    python paper_scripts/mondrian_conformal.py --section mondrian_conformal_k528
"""

import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

HERE = Path(__file__).resolve().parent.parent
MONDRIAN_COLOR, QR_COLOR = "#2a6fb0", "#d4731c"
X_LABEL = {"dist": "Mahalanobis distance of the basin-centred state", "sim": "Simulated flow + floor (mm/d, log)"}
Y_LIM = (-1.2, 2.5)


def score(ev, variants, quantiles, percentiles):
    """Interval score, misses, coverage and width per group of days."""
    groups = {"all days": np.ones(len(ev), bool)}
    for pct in percentiles:
        thr = ev.groupby("basin").obs.transform(lambda o: o.quantile(pct / 100))
        groups[f"obs > p{pct}"] = (ev.obs > thr).values
    alpha = 1 - (quantiles[1] - quantiles[0])
    rows = []
    for g, msk in groups.items():
        d = ev[msk]
        for v in variants:
            lo, hi = d[f"{v}_res_lo"], d[f"{v}_res_hi"]
            below, above = (lo - d.residual).clip(lower=0), (d.residual - hi).clip(lower=0)
            rows.append({"group": g, "n_days": int(msk.sum()), "variant": v,
                         "interval_score": ((hi - lo) + 2 / alpha * (below + above)).mean(),
                         "miss_below": (d.residual < lo).mean(), "miss_above": (d.residual > hi).mean(),
                         "coverage": ((d.residual >= lo) & (d.residual <= hi)).mean(), "width": (hi - lo).mean()})
    return pd.DataFrame(rows)


def plot_fit(cal, r_cal, ev, bins, floor, stem, out_cfg):
    """Calibration residuals with the bin quantiles and the matching MLP curve."""
    plt.rcParams.update({"font.size": 12, "pdf.fonttype": 42 if out_cfg["embed_fonts"] else 3})
    cols = list(bins.bin_by.unique())
    fig, axes = plt.subplots(1, len(cols), figsize=(6.2 * len(cols) + 0.8, 4.6), squeeze=False)
    for i, (ax, col) in enumerate(zip(axes[0], cols)):
        shift = floor if col == "sim" else 0.0            # sim on a log axis: sim + floor
        x = cal[col].to_numpy() + shift
        ok = (x > 0) & (r_cal >= Y_LIM[0]) & (r_cal <= Y_LIM[1])
        hb = ax.hexbin(x[ok], r_cal[ok], gridsize=70, bins="log", cmap="Greys", mincnt=1, linewidths=0,
                       xscale="log" if col == "sim" else "linear")
        b = bins[bins.bin_by == col]
        edges = np.r_[b["from"].values[0], b["to"].values] + shift
        edges[0], edges[-1] = x[ok].min(), x[ok].max()
        for q in ("r_lo", "r_hi"):
            ax.stairs(b[q].values, edges, color=MONDRIAN_COLOR, lw=2, baseline=None)
        if f"{col}_flow_hi" in ev:                       # quantile MLP with this variable as its only input
            e = ev.sort_values(col)
            pick = np.linspace(0, len(e) - 1, 4000).astype(int)
            e = e.iloc[pick]
            ex = e[col].to_numpy() + shift
            for side in ("lo", "hi"):
                flow = e[f"{col}_flow_{side}"].to_numpy()
                keep = (flow > 0) & (ex > 0)                # clipped at 0: quantile not recoverable
                ax.plot(ex[keep], ((flow - e.sim.to_numpy()) / (e.sim.to_numpy() + floor))[keep],
                        color=QR_COLOR, lw=2)
        ax.axhline(0, color="0.5", lw=0.8, ls=":")
        ax.set_ylim(*Y_LIM)
        ax.set_xlabel(X_LABEL.get(col, col))
        if i == 0:
            ax.set_ylabel("Relative residual (obs - sim) / (sim + floor)")
        ax.text(0.0, 1.02, f"({chr(97 + i)})", transform=ax.transAxes, fontweight="bold", va="bottom")
    fig.colorbar(hb, ax=axes[0].tolist(), pad=0.02, fraction=0.03, label="Calibration days (count)")
    axes[0][0].legend(handles=[mlines.Line2D([], [], color=MONDRIAN_COLOR, lw=2, label="Mondrian conformal 5% / 95%"),
                               mlines.Line2D([], [], color=QR_COLOR, lw=2, label="Quantile MLP 5% / 95%")],
                      loc="upper left", framealpha=0.9)
    for fmt in out_cfg["formats"]:
        fig.savefig(f"{stem}.{fmt}", dpi=out_cfg["dpi"], bbox_inches="tight")
        print(f"  -> {stem}.{fmt}")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--section", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))[a.section]
    floor, (q_lo, q_hi), n_bins = cfg["floor"], cfg["quantiles"], cfg["n_bins"]
    bands_dir, out = Path(cfg["bands_dir"]), Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cal_name = {"cqr": "validation basins", "fit": "train basins"}[cfg["calibration"]]
    cal = pd.read_pickle(bands_dir / f"{cfg['calibration']}_days.pkl")
    ev = pd.read_pickle(bands_dir / "eval_bands.pkl")
    r_cal = (cal.residual / (cal.sim + floor)).to_numpy()
    alpha = 1 - (q_hi - q_lo)
    print(f"Calibration ({cfg['calibration']}): {cal.basin.nunique()} {cal_name} x validation period, {len(cal):,} days; scored: "
          f"{ev.basin.nunique()} test basins x test period, {len(ev):,} days (from {bands_dir})")

    # classes: 0 = inside the split_sigma shell, 1 = beyond (one class for all days without a split)
    classes = {"": (np.zeros(len(cal), int), np.zeros(len(ev), int))}
    if cfg.get("split_sigma") is not None:
        dims = int(pd.read_csv(bands_dir / "distance_summary.csv").dims.iloc[0])
        cut = cfg["split_sigma"] * np.sqrt(dims)
        classes["_split"] = ((cal.dist > cut).astype(int).values, (ev.dist > cut).astype(int).values)
        print(f"Split at d = {cfg['split_sigma']} x sqrt({dims}) = {cut:.2f}: beyond on {(cal.dist > cut).mean():.1%} "
              f"of calibration days, {(ev.dist > cut).mean():.1%} of scored days")

    bins, names = [], []
    for col in cfg["bin_by"]:
        for suffix, (c_cal, c_ev) in classes.items():
            v = f"mondrian_{col}{suffix}"
            lo_d, hi_d = np.full(len(ev), np.nan), np.full(len(ev), np.nan)
            for c in np.unique(c_cal):                # one Mondrian model per class
                x_cal, rc = cal[col].values[c_cal == c], r_cal[c_cal == c]
                edges = np.quantile(x_cal, np.linspace(0, 1, n_bins + 1))
                edges[0], edges[-1] = -np.inf, np.inf
                k_cal = np.clip(np.searchsorted(edges, x_cal, side="right") - 1, 0, n_bins - 1)
                lo, hi = np.empty(n_bins), np.empty(n_bins)
                for j in range(n_bins):
                    r = rc[k_cal == j]
                    level = min(1.0, (1 - alpha / 2) * (1 + 1 / len(r)))
                    lo[j], hi[j] = np.quantile(r, [1 - level, level])
                    bins.append({"variant": v, "bin_by": col, "class": c, "bin": j, "from": edges[j],
                                 "to": edges[j + 1], "n_cal_days": len(r), "level": level, "r_lo": lo[j], "r_hi": hi[j]})
                m = c_ev == c
                k = np.clip(np.searchsorted(edges, ev[col].values[m], side="right") - 1, 0, n_bins - 1)
                lo_d[m], hi_d[m] = lo[k], hi[k]
            ev[f"{v}_flow_lo"] = np.maximum(ev.sim + lo_d * (ev.sim + floor), 0)
            ev[f"{v}_flow_hi"] = np.maximum(ev.sim + hi_d * (ev.sim + floor), 0)
            ev[f"{v}_res_lo"], ev[f"{v}_res_hi"] = ev[f"{v}_flow_lo"] - ev.sim, ev[f"{v}_flow_hi"] - ev.sim
            names.append(v)
    bins = pd.DataFrame(bins)
    bins.to_csv(out / "mondrian_bins.csv", index=False)
    print(bins.round(4).to_string(index=False))

    variants = names + list(cfg["compare"])
    res = score(ev, variants, cfg["quantiles"], cfg["extreme_percentiles"])
    res.to_csv(out / "scores.csv", index=False)
    ev[["basin", "time", "obs", "sim", "residual", "dist"] +
       [f"{v}_{t}_{e}" for v in names for t in ("flow", "res") for e in ("lo", "hi")]].to_pickle(out / "eval_bands.pkl")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n" + res.pivot_table(index=["group", "n_days"], columns="variant", sort=False,
                                     values=["interval_score", "coverage", "width"]).to_string())
    fig_dir = Path(cfg["figure_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_fit(cal, r_cal, ev, bins[bins.variant == "mondrian_" + bins.bin_by], floor, fig_dir / "mondrian_conformal_fit",
             yaml.safe_load(open(HERE / "plot_config.yaml"))["output"])
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
