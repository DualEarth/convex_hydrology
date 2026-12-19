"""Extrapolation distance of each test basin against its NSE, in the PCA space of the cell states.

Distances are averaged over each basin's test days:
    distance from the convex hull of the training states (days outside the hull)
    Mahalanobis distance to the training states (all days, and days outside the hull)
    distance to the training centroid (all days)

The hull is built from max_hull_pts randomly drawn training states. The distance of an outside day is
measured to the nearest hull vertex.

Outputs: distances per basin, bootstrapped Spearman correlations and a four-panel figure.

Usage:
    python paper_scripts/hull_analysis.py --section hull_analysis_k528_pca7_mean
    options: --agg sum (summed distances), --from-csv (redraw only), --viz basin (3D view)
"""

import sys
import time
import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns
from scipy.spatial import ConvexHull, KDTree, QhullError
from sklearn.covariance import LedoitWolf

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE))
from utils import bootstrap_spearman, bootstrap_loess, binned_trend

_SECTION = sys.argv[sys.argv.index("--section") + 1] if "--section" in sys.argv else "hull_analysis"
CFG = yaml.safe_load(open(_HERE / "config.yaml"))[_SECTION]
PCFG = yaml.safe_load(open(_HERE / "plot_config.yaml"))
MCFG = PCFG["hull_mean"]
PANEL = {**PCFG["panel"], **MCFG.get("panel", {})}

STYLE = PCFG["style"]

# use the latest saved epoch
RUN_DIR = Path(CFG["run_dir"])
if CFG.get("source") != "extracted":
    raise ValueError("this paper copy reads npz files only: set source: extracted in the config section")
EPOCH = max(int(f.stem.removeprefix("model_epoch")) for f in RUN_DIR.glob("model_epoch*.pt"))
NSE_FILE = RUN_DIR / "test" / f"model_epoch{EPOCH:03d}" / "test_metrics.csv"
OUTPUT_DIR = Path(CFG["output_dir"]) if CFG.get("output_dir") else RUN_DIR / CFG.get("output_subdir", "analysis_plots")


# Data loading
def load_extracted():
    """Load the training states, test states per basin and NSE."""
    pred = RUN_DIR / "lstm_predictions"
    tr = np.load(pred / f"train_basins_trainperiod_{CFG['state_tag']}_epoch{EPOCH:03d}.npz", allow_pickle=True)["z"]
    d = np.load(pred / f"test_basins_{CFG['test_file_years']}_{CFG['state_tag']}_epoch{EPOCH:03d}.npz",
                allow_pickle=True)
    keep = (pd.to_datetime(d["date"]) >= pd.Timestamp(CFG["test_start"])) & ~np.isnan(d["z"]).any(axis=1)
    basin, z = d["basin"].astype(str)[keep], d["z"][keep]
    basin_data = {}
    for b in np.unique(basin):
        basin_data[b] = z[basin == b]
    nse_map = load_nse(NSE_FILE, CFG["nse_basin_col"], CFG["nse_score_col"])   # NSE from the model evaluation
    missing = sorted(set(basin_data) - set(nse_map))
    if missing:
        raise ValueError(f"{len(missing)} test basins missing from {NSE_FILE.name}: {missing[:5]}")
    print(f"Extracted: train {len(tr):,} points, test {len(basin_data)} basins from {CFG['test_start']}; "
          f"NSE from {NSE_FILE.relative_to(RUN_DIR)}")
    return tr[~np.isnan(tr).any(axis=1)], basin_data, nse_map


def load_nse(nse_file, basin_col, score_col):
    # basin ids as str: CAMELS ids have leading zeros (01013500) that int parsing drops
    df = pd.read_csv(nse_file, dtype={basin_col: str})
    return df.set_index(basin_col)[score_col].to_dict()


# Geometry
def subsample(data, max_pts, rng):
    if len(data) <= max_pts:
        return data
    return data[rng.choice(len(data), size=max_pts, replace=False)]


def build_hull(train_data):
    # 7D facet count (and inside-test cost) explodes with point count, so subsample. With shell_pct the
    # hull points come from the outskirts only: train points whose Mahalanobis radius lies between the two
    # percentiles (inner points cannot be vertices; beyond the upper one are extremes that inflate the hull)
    rng = np.random.default_rng(CFG["rng_seed"])
    pool = train_data
    if CFG.get("shell_pct"):
        r = mahalanobis(train_data, train_data)
        lo, hi = np.percentile(r, CFG["shell_pct"])
        pool = train_data[(r >= lo) & (r <= hi)]
        print(f"Hull shell: Mahalanobis radius {lo:.2f}..{hi:.2f} (pct {CFG['shell_pct']}), {len(pool):,} train points.")
    hull_data = subsample(pool, CFG["max_hull_pts"], rng)
    print(f"Building convex hull on {len(hull_data)} of {len(train_data)} train points.")
    hull = ConvexHull(hull_data)
    return hull, KDTree(hull_data[hull.vertices])


def dist_to_hull(points, hull, tree):
    # Inside test via facet inequalities (A @ x + b <= 0); Delaunay.find_simplex is
    # intractably slow in 7D. Outside points get their distance to the nearest hull vertex.
    dists, _ = tree.query(points)
    A, b = hull.equations[:, :-1], hull.equations[:, -1]
    batch = max(1, int(2.5e7 // len(A)))   # points x facets block of ~200 MB
    inside = np.empty(len(points), dtype=bool)
    for i in range(0, len(points), batch):
        inside[i:i + batch] = np.all(points[i:i + batch] @ A.T + b <= 1e-7, axis=1)
    dists[inside] = 0.0
    return dists


def mahalanobis(train_data, points):
    cov = LedoitWolf().fit(train_data)
    diff = points - cov.location_
    return np.sqrt(np.clip(np.sum(diff @ cov.get_precision() * diff, axis=1), 0, None))


def spread_volume(pts, rng):
    if len(pts) < 4:
        return 0.0
    try:
        return ConvexHull(subsample(pts, CFG["max_volume_pts"], rng)).volume
    except QhullError:  # degenerate (flat) state cloud
        return 0.0


# Per-basin metrics
def compute_per_basin_metrics(basin_data, train_data):
    hull, tree = build_hull(train_data)
    print(f"Hull: {len(hull.vertices)} vertices, {len(hull.equations)} facets.")
    chk = subsample(train_data, 20000, np.random.default_rng(CFG["rng_seed"] + 1))
    print(f"Train points outside the hull (sanity check): {(dist_to_hull(chk, hull, tree) > 0).mean():.1%}")
    all_points = np.vstack(list(basin_data.values()))

    print("Computing Mahalanobis, hull and centroid distances...")
    all_mahal = mahalanobis(train_data, all_points)
    all_hull_dist = dist_to_hull(all_points, hull, tree)
    all_cent_dist = np.linalg.norm(all_points - train_data.mean(axis=0), axis=1)

    vol_rng = np.random.default_rng(CFG["rng_seed"])
    rows, idx = [], 0
    for basin_id, pts in basin_data.items():
        n = len(pts)
        mahal = all_mahal[idx:idx + n]
        hull_dist = all_hull_dist[idx:idx + n]
        ex = hull_dist > 0
        rows.append({
            "basin_id":                               basin_id,
            "n_points":                               n,
            "n_extrapolated":                         int(ex.sum()),
            "mean_distance_convex_hull":              float(hull_dist[ex].mean()) if ex.any() else np.nan,
            "mean_mahalanobis_distance_extrapolated": float(mahal[ex].mean()) if ex.any() else np.nan,
            "mean_distance_hull_center":              float(all_cent_dist[idx:idx + n].mean()),
            "mean_mahalanobis_distance":              float(mahal.mean()),
            "sum_distance_convex_hull":               float(hull_dist[ex].sum()),     # 0 without extrapolated days
            "sum_mahalanobis_distance_extrapolated":  float(mahal[ex].sum()),
            "sum_distance_hull_center":               float(all_cent_dist[idx:idx + n].sum()),
            "sum_mahalanobis_distance":               float(mahal.sum()),
            "basin_spread_volume":                    spread_volume(pts, vol_rng),
        })
        idx += n

    print(f"Computed metrics for {len(rows)} basins.")
    return pd.DataFrame(rows), hull


# Statistics per metric
def analyse_metric(df, column, label):
    print(f"\n── {column} ──")
    sub = df[["NSE", column]].dropna()
    x_all, y_all = sub[column].values, sub["NSE"].values
    pos = x_all > 0  # LOESS / binned trend live on the log axis
    if pos.sum() < 10:
        print(f"  [WARN] Only {pos.sum()} non-zero points, skipping.")
        return None

    # Spearman on ALL basins (including zero-distance ones)
    boot_sp = bootstrap_spearman(x_all, y_all, n_boot=CFG["n_bootstrap"],
                                 ci=CFG["ci_level"], seed=CFG["rng_seed"])
    loess = bootstrap_loess(x_all[pos], y_all[pos], n_boot=CFG["loess_n_bootstrap"],
                            ci=CFG["ci_level"], seed=CFG["rng_seed"])
    bins = binned_trend(x_all[pos], y_all[pos], n_bins=CFG["n_bins"])

    print(f"  Spearman r={boot_sp['spearman_r']:.3f} "
          f"[{boot_sp['ci_lo']:.3f}, {boot_sp['ci_hi']:.3f}]  P(r<0)={boot_sp['p_negative']:.3f}")
    return {"column": column, "label": label, "x": x_all[pos], "y": y_all[pos],
            "n_total": len(x_all), "boot_sp": boot_sp, "loess": loess, "bins": bins}


# Plots
def setup_style():
    sns.set_theme(style=STYLE["seaborn_theme"])  # resets rcParams, so it goes first
    fs = max(12, STYLE["font_size"])
    plt.rcParams.update({"font.size": fs, "xtick.labelsize": fs, "ytick.labelsize": fs})
    if PCFG["output"]["embed_fonts"]:
        plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})


def save_figure(fig, stem):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for fmt in PCFG["output"]["formats"]:
        fig.savefig(OUTPUT_DIR / f"{stem}.{fmt}", dpi=PCFG["output"]["dpi"], bbox_inches="tight")
        print(f"  Saved: {stem}.{fmt}")
    plt.close(fig)


def _log10_label(x, _pos=None):
    """Tick label: log10 of the value, one decimal."""
    return f"{round(np.log10(x), 1) + 0.0:g}"   # + 0.0 turns -0.0 into 0


def plot_panel(results, stem, legend):
    """One row per metric: scatter with LOESS band, and binned trend."""
    p = PANEL
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(p["width"], p["row_height"] * n),
                             gridspec_kw={"width_ratios": p["width_ratios"]}, squeeze=False)

    # same NSE range on every sub-panel
    y_concat = np.concatenate([r["y"] for r in results])
    y_pad = p["y_pad"] * (y_concat.max() - y_concat.min())
    y_lim = (y_concat.min() - y_pad, y_concat.max() + y_pad)

    for i, r in enumerate(results):
        ax, ax2 = axes[i]
        x_grid, obs_loess, lo, hi = r["loess"]
        bins = r["bins"]
        # log x axis tight to the data; ticks at its min/max, labelled with log10 of the value
        x_lo, x_hi = r["x"].min(), r["x"].max()
        x_pad = (x_hi / x_lo) ** p["x_pad"]
        x_lim = (x_lo / x_pad, x_hi * x_pad)

        # Left: scatter + bootstrapped LOESS band
        ax.scatter(r["x"], r["y"], c=r["y"], cmap=STYLE["cmap"], s=p["point_size"],
                   alpha=STYLE["point_alpha"], zorder=3)
        ax.fill_between(x_grid, lo, hi, alpha=STYLE["ci_alpha"], color=STYLE["color"])
        ax.plot(x_grid, obs_loess, color=STYLE["color"], lw=p["line_width"])
        ax.axhline(np.median(r["y"]), **p["median_nse_line"])
        ax.axvline(np.median(r["x"]), **p["median_distance_line"])
        ax.set_ylabel("NSE", fontsize=p["axis_label_size"])
        ax.text(*p["letter_position"], f"({'abcdefgh'[i]})", transform=ax.transAxes, fontweight="bold",
                fontsize=p["axis_label_size"])

        # Right: binned mean ± 1 SD; shares the NSE axis, so no y tick labels
        ax2.errorbar(bins["x_centre"], bins["mean"], yerr=bins["std"], fmt="o-",
                     color=STYLE["color"], **p["errorbar"])
        ax2.tick_params(axis="y", labelleft=False)

        for a in (ax, ax2):
            a.set_xscale("log")
            a.set_xlim(x_lim)
            a.set_ylim(y_lim)
            a.grid(True, alpha=STYLE["grid_alpha"])
            a.xaxis.set_major_locator(mticker.FixedLocator([x_lo, x_hi]))
            a.xaxis.set_major_formatter(mticker.FuncFormatter(_log10_label))
            a.xaxis.set_minor_locator(mticker.NullLocator())

    fig.subplots_adjust(**p["subplots_adjust"])

    # keep the min/max labels inside their own axes so neighbouring panels don't collide
    fig.canvas.draw()
    for a in axes.flat:
        lo_label, hi_label = a.get_xticklabels()
        lo_label.set_horizontalalignment("left")
        hi_label.set_horizontalalignment("right")

    if legend:
        c = STYLE["color"]
        handles = [
            mlines.Line2D([], [], marker="o", linestyle="", color=c, alpha=STYLE["point_alpha"],
                          label="Test basin (coloured by NSE)"),
            mlines.Line2D([], [], color=c, lw=p["line_width"], label="LOESS trend"),
            mpatches.Patch(color=c, alpha=STYLE["ci_alpha"], label=f"LOESS {CFG['ci_level']}% bootstrap CI"),
            mlines.Line2D([], [], marker="o", color=c, label="Binned mean NSE ± 1 SD"),
            mlines.Line2D([], [], **p["median_nse_line"], label="Median NSE"),
            mlines.Line2D([], [], **p["median_distance_line"], label="Median distance"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                   ncol=p["legend_ncol"], frameon=False, fontsize=p["legend_font_size"])

    save_figure(fig, stem)


# Optional 3D view (needs pyvista)
def visualise_3d(train_data, basin_data, nse_map, hull, color_mode):
    import pyvista as pv
    import matplotlib.colors as mcolors

    pv.global_theme.font.size = 14
    pv.set_plot_theme("document")
    plotter = pv.Plotter(window_size=(1200, 900))

    mesh = pv.PolyData(train_data)
    mesh.faces = np.hstack([[3, *f] for f in hull.simplices])
    plotter.add_mesh(mesh, color="brown", opacity=0.25, show_edges=True)
    plotter.add_points(train_data, color="blue", point_size=4, render_points_as_spheres=True)
    legend = [["Convex Hull (Train)", "brown"], ["Train Data", "blue"]]

    if color_mode == "basin":
        colors = plt.get_cmap("tab20").colors
        for i, (basin, pts) in enumerate(basin_data.items()):
            c = colors[i % len(colors)]
            plotter.add_points(pts, color=c, point_size=7, render_points_as_spheres=True)
            legend.append([f"Basin {basin}", c])
        title = "Cell States — Coloured by Basin ID"
    else:
        valid = [v for v in nse_map.values() if not np.isnan(v)]
        vmin, vmax = min(valid), max(valid)
        cmap, norm = plt.get_cmap("RdYlGn"), mcolors.Normalize(vmin=vmin, vmax=vmax)
        for basin, pts in basin_data.items():
            nv = nse_map.get(basin, np.nan)
            col = (0.5, 0.5, 0.5) if np.isnan(nv) else cmap(norm(nv))[:3]
            plotter.add_points(pts, color=col, point_size=7, render_points_as_spheres=True)
        cloud = pv.PolyData(np.vstack(list(basin_data.values())))
        cloud["NSE"] = np.concatenate([np.full(len(pts), nse_map.get(b, np.nan)) for b, pts in basin_data.items()])
        plotter.add_mesh(cloud, scalars="NSE", cmap="RdYlGn", clim=[vmin, vmax], point_size=0,
                         show_scalar_bar=True, scalar_bar_args={"title": "NSE", "vertical": True})
        title = "Cell States — Coloured by NSE Score"

    plotter.add_legend(labels=legend, bcolor="white", border=True, size=(0.18, 0.12))
    plotter.show(title=title)


# Main
def metric_set(agg):
    """Metrics to plot for the chosen aggregation (mean or sum)."""
    if agg == "mean":
        return MCFG["metrics"]
    return [{"column": "sum_" + m["column"].removeprefix("mean_"),
             "label": m["label"].replace("Mean ", "Summed ")} for m in MCFG["metrics"]]


def main(viz_mode=None, from_csv=False, agg="mean"):
    t0 = time.perf_counter()
    csv_path = OUTPUT_DIR / f"{MCFG['figure']}_basin_metrics.csv"

    if from_csv:
        print(f"Loading cached per-basin metrics from {csv_path}")
        df = pd.read_csv(csv_path, dtype={"basin_id": str})
        if not df.columns.str.startswith("sum_").any():
            raise ValueError(f"{csv_path.name} has no sum_* columns (older run): rerun without --from-csv")
    else:
        print(f"Run: {RUN_DIR}  (epoch {EPOCH})")
        train_data, basin_data, nse_map = load_extracted()
        print(f"Train: {train_data.shape[0]} points, dim {train_data.shape[1]}")

        df, hull = compute_per_basin_metrics(basin_data, train_data)
        df["NSE"] = df["basin_id"].map(nse_map)
        df = df[df["NSE"] > CFG["nse_min_filter"]].copy()
        print(f"Basins after NSE > {CFG['nse_min_filter']} filter: {len(df)}")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
    print(f"Basins: {len(df)}")

    setup_style()
    # statistics for both aggregations (both go into the summary csv); the figure shows --agg only
    results = {a: [r for r in (analyse_metric(df, m["column"], m["label"]) for m in metric_set(a)) if r is not None]
               for a in ("mean", "sum")}
    stem = MCFG["figure"] if agg == "mean" else (MCFG["figure"].replace("mean", "sum") if "mean" in MCFG["figure"]
                                                 else MCFG["figure"] + "_sum")
    if results[agg]:
        plot_panel(results[agg], stem, MCFG.get("legend", True))
    summary = pd.DataFrame([{
        "aggregation":      a,
        "plotted":          a == agg,
        "distance_metric":  r["column"],
        "n_basins_total":   r["n_total"],
        "n_basins_nonzero": len(r["x"]),
        "spearman_r":       round(r["boot_sp"]["spearman_r"], 3),
        "spearman_ci_lo":   round(r["boot_sp"]["ci_lo"], 3),
        "spearman_ci_hi":   round(r["boot_sp"]["ci_hi"], 3),
        "p_negative":       round(r["boot_sp"]["p_negative"], 3),
    } for a in ("mean", "sum") for r in results[a]])
    summary.to_csv(OUTPUT_DIR / f"{MCFG['figure']}_bootstrap_summary.csv", index=False)
    print(f"\nBootstrap summary (figure: {stem}, {agg}):\n{summary.to_string(index=False)}")

    if viz_mode:
        visualise_3d(train_data, basin_data, nse_map, hull, viz_mode)

    print(f"\nTotal runtime: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", default="hull_analysis", help="config.yaml section (read at import)")
    parser.add_argument("--viz", choices=["basin", "nse"], default=None,
                        help="Optional 3D visualisation colour mode.")
    parser.add_argument("--agg", choices=["mean", "sum"], default="mean",
                        help="per-basin aggregation of the distances shown in the figure (default mean); "
                             "the csv files always hold both")
    parser.add_argument("--from-csv", action="store_true",
                        help="Reuse basin_metrics.csv from a previous run and only redo the "
                             "bootstrap + plots (fast, for iterating on plot_config.yaml).")
    args = parser.parse_args()
    if args.viz and args.from_csv:
        parser.error("--viz needs the raw states; it can't be combined with --from-csv")
    main(viz_mode=args.viz, from_csv=args.from_csv, agg=args.agg)
