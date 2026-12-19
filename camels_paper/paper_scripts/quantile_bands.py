"""90% prediction intervals for streamflow in ungauged basins, with and without the state distance.

Method:
    1. Centre the cell states of each basin on the basin's own mean. Test basins use their test-period
       mean, which needs no observed flow.
    2. Compute the Mahalanobis distance of each day to the centred training states.
    3. Fit an MLP to the 5% and 95% quantiles of the relative residual (obs - sim) / (sim + floor), using
       the training basins in the validation period. Inputs: simulated flow, distance, or both.
    4. Calibrate the intervals on the validation basins with conformalized quantile regression
       (Romano et al., 2019): per edge, symmetric, or separately for days inside and beyond split_sigma.

Scores are computed on test basins with NSE > nse_min_filter in the test period, for all days and for
high flows (observed flow above each basin's own percentiles).

Outputs: scores.csv (interval score, coverage, width), the daily intervals, the calibration days used
by mondrian_conformal.py, and the calibration corrections.

Usage:
    python paper_scripts/quantile_bands.py --section quantile_bands_k528
"""

import re
import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf

HERE = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CHUNK = 200_000


# Data
def nh_period(run, name):
    """Start and end date of a period in the run config."""
    txt = (run / "config.yml").read_text()
    get = lambda k: pd.to_datetime(re.search(rf"^{name}_{k}_date: (\S+)", txt, re.M).group(1), dayfirst=True)
    return get("start"), get("end")


def load(run, name, tag, epoch, period):
    """Load the days of one period with finite states."""
    d = np.load(run / "lstm_predictions" / f"{name}_{tag}_epoch{epoch:03d}.npz", allow_pickle=True)
    date = pd.to_datetime(d["date"])
    z = d["z"]
    ok = np.isfinite(z).all(axis=1) & (date >= period[0]) & (date <= period[1])
    df = pd.DataFrame({"basin": d["basin"][ok].astype(str), "time": date[ok], "obs": d["obs"][ok],
                       "sim": d["sim"][ok]})
    return df, z[ok].astype(np.float32)


def centre(z, basin, means=None):
    """Subtract each basin mean from its states, in place; return the means."""
    if means is None:
        means = {b: z[basin == b].mean(axis=0, dtype=np.float64) for b in np.unique(basin)}
    for b in np.unique(basin):
        i = basin == b
        z[i] -= means[b].astype(np.float32)
    return means


def mahalanobis(z, cov):
    out = np.empty(len(z))
    for i in range(0, len(z), CHUNK):
        d = z[i:i + CHUNK].astype(np.float64) - cov.location_
        out[i:i + CHUNK] = np.sqrt(np.clip(((d @ cov.precision_) * d).sum(axis=1), 0, None))
    return out


# Quantile model
class QuantileMLP(nn.Module):
    def __init__(self, n_in, hidden):
        super().__init__()
        layers, w = [], n_in
        for h in hidden:
            layers += [nn.Linear(w, h), nn.ReLU()]
            w = h
        self.body, self.out = nn.Sequential(*layers), nn.Linear(w, 2)

    def forward(self, x):
        o = self.out(self.body(x))
        return torch.stack([o[:, 0], o[:, 0] + F.softplus(o[:, 1])], dim=1)   # q_lo <= q_hi


def fit_predict(X, y, basins, X_preds, m):
    """Fit the quantile MLP (early stopping on held-out basins) and predict."""
    rng = np.random.default_rng(m["seed"])
    ub = np.unique(basins)
    is_val = np.isin(basins, rng.choice(ub, int(len(ub) * m["val_basin_frac"]), replace=False))
    mu, sd = X[~is_val].mean(axis=0), X[~is_val].std(axis=0) + 1e-6
    t = lambda a: torch.tensor(a, device=DEVICE)
    Xf, yf, Xv, yv = t((X[~is_val] - mu) / sd), t(y[~is_val]), t((X[is_val] - mu) / sd), t(y[is_val])
    taus = t(np.array(m["quantiles"], np.float32))
    pinball = lambda q, yy: torch.maximum(taus * (yy[:, None] - q), (taus - 1) * (yy[:, None] - q)).mean()
    torch.manual_seed(m["seed"])
    net = QuantileMLP(X.shape[1], m["hidden"]).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=m["lr"], weight_decay=m["weight_decay"])
    best, best_state, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(m["epochs"]):
        net.train()
        for idx in torch.randperm(len(Xf), device=DEVICE).split(m["batch_size"]):
            loss = pinball(net(Xf[idx]), yf[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = pinball(net(Xv), yv).item()
        if v < best:
            best, best_state, best_epoch, wait = v, {k: x.clone() for k, x in net.state_dict().items()}, epoch + 1, 0
        elif (wait := wait + 1) >= m["patience"]:
            break
    net.load_state_dict(best_state)
    n_val = len(np.unique(basins[is_val]))
    print(f"    best epoch {best_epoch} (held-out-basin pinball {best:.4f}; {len(ub) - n_val} fit / {n_val} "
          f"early-stopping basins)")
    with torch.no_grad():
        return [torch.cat([net(b) for b in t((Xp - mu) / sd).split(65536)]).cpu().numpy() for Xp in X_preds]


def cqr_correction(q, y, mode, alpha):
    """Lower and upper conformal corrections from the calibration days."""
    n = len(y)
    if mode == "symmetric":
        Q = np.quantile(np.maximum(q[:, 0] - y, y - q[:, 1]), min(1.0, (1 - alpha) * (1 + 1 / n)))
        return Q, Q
    level = min(1.0, (1 - alpha / 2) * (1 + 1 / n))
    return np.quantile(q[:, 0] - y, level), np.quantile(y - q[:, 1], level)


def features(df, inputs):
    return np.column_stack([df[c].to_numpy(np.float32) for c in inputs]).astype(np.float32)


def score(ev, variants, quantiles, percentiles, cut=None):
    groups = {"all days": np.ones(len(ev), bool)}
    for pct in percentiles:
        thr = ev.groupby("basin").obs.transform(lambda o: o.quantile(pct / 100))
        groups[f"obs > p{pct}"] = (ev.obs > thr).values
    if cut is not None:                           # groups known when the band is issued: the distance flag
        groups[f"dist <= {cut:.2f}"] = (ev.dist <= cut).values
        groups[f"dist > {cut:.2f}"] = (ev.dist > cut).values
        for pct in percentiles:
            groups[f"dist > {cut:.2f} & obs > p{pct}"] = groups[f"dist > {cut:.2f}"] & groups[f"obs > p{pct}"]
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


# Main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--section", required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(open(HERE / "config.yaml"))[a.section]
    run, epoch, tag, years = Path(cfg["run"]), cfg["epoch"], cfg["state_tag"], cfg["file_years"]
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    per = {k: nh_period(run, k) for k in ("train", "validation", "test")}
    print(f"Run {run.name}, epoch {epoch}, {tag}; periods " +
          ", ".join(f"{k} {s:%Y-%m-%d}..{e:%Y-%m-%d}" for k, (s, e) in per.items()) + f" | device {DEVICE}")

    # training cloud: train basins x train period, each centred on its own mean; LedoitWolf covariance
    tr, z = load(run, "train_basins_trainperiod", tag, epoch, per["train"])
    means = centre(z, tr.basin.values)
    sub = np.random.default_rng(cfg["seed"]).choice(len(z), min(len(z), cfg["cloud_max_pts"]), replace=False)
    cov = LedoitWolf().fit(z[sub].astype(np.float64))
    d_cloud = mahalanobis(z, cov)
    print(f"Training cloud: {tr.basin.nunique()} train basins, {len(z):,} days x {z.shape[1]}D "
          f"(covariance from {len(sub):,}); LedoitWolf shrinkage {cov.shrinkage_:.2e}; "
          f"distance median {np.median(d_cloud):.2f}, p99 {np.percentile(d_cloud, 99):.2f}")
    del z, tr

    # fit days: train basins x validation period, centred with their train-period means
    fit, z = load(run, f"train_basins_{years}", tag, epoch, per["validation"])
    keep = fit.basin.isin(means).values
    fit, z = fit[keep].reset_index(drop=True), z[keep]
    centre(z, fit.basin.values, means)
    fit["dist"] = mahalanobis(z, cov)
    del z
    # scored days: test basins x test period, centred on their own test-period mean
    te, z = load(run, f"test_basins_{years}", tag, epoch, per["test"])
    centre(z, te.basin.values)
    te["dist"] = mahalanobis(z, cov)
    del z
    # CQR days: validation basins x cqr period, centred on their own mean over these days
    cq_cfg = cfg.get("cqr")
    cq = None
    if cq_cfg:
        cq, z = load(run, f"valid_basins_{years}", tag, epoch, nh_period(run, cq_cfg["period"]))
        centre(z, cq.basin.values)
        cq["dist"] = mahalanobis(z, cov)
        del z

    floor, m = cfg["floor"], cfg["mlp"]
    for df in [d for d in (fit, te, cq) if d is not None]:
        df.dropna(subset=["obs", "sim"], inplace=True)
        df["residual"] = df.obs - df.sim
        df["y"] = (df.residual / (df.sim + floor)).astype(np.float32)
    nse = pd.read_csv(run / "test" / f"model_epoch{epoch:03d}" / "test_metrics.csv", dtype={"basin": str}).set_index("basin").NSE
    scored = sorted(set(te.basin) & set(nse[nse > cfg["nse_min_filter"]].index))
    te = te[te.basin.isin(scored)].reset_index(drop=True)
    sets = [("training cloud: train basins x train", len(means), d_cloud),
            ("fit: train basins x validation", fit.basin.nunique(), fit.dist.values),
            ("scored: test basins x test", te.basin.nunique(), te.dist.values)] + \
           ([(f"CQR: validation basins x {cq_cfg['period']}", cq.basin.nunique(), cq.dist.values)] if cq is not None else [])
    summary = pd.DataFrame([{"set": n, "n_basins": nb, "n_days": len(d), "dims": len(cov.location_),
                             **{f"dist_p{q}": np.percentile(d, q) for q in (5, 50, 95, 99)}} for n, nb, d in sets])
    summary.to_csv(out / "distance_summary.csv", index=False)
    print(f"Fit: {fit.basin.nunique()} train basins x validation period, {len(fit):,} days; scored: {len(scored)} "
          f"test basins with NSE > {cfg['nse_min_filter']:g}, {len(te):,} days"
          + (f"; CQR: {cq.basin.nunique()} validation basins x {cq_cfg['period']}, {len(cq):,} days" if cq is not None else ""))
    print(summary.round(2).to_string(index=False))

    def add_band(name, q):
        te[f"{name}_flow_lo"] = np.maximum(te.sim + q[:, 0] * (te.sim + floor), 0)
        te[f"{name}_flow_hi"] = np.maximum(te.sim + q[:, 1] * (te.sim + floor), 0)
        te[f"{name}_res_lo"], te[f"{name}_res_hi"] = te[f"{name}_flow_lo"] - te.sim, te[f"{name}_flow_hi"] - te.sim

    alpha = 1 - (m["quantiles"][1] - m["quantiles"][0])
    names, corr = list(cfg["variants"]), []
    sig = cq_cfg.get("split_sigma") if cq_cfg else None
    cut = sig * np.sqrt(len(cov.location_)) if sig is not None else None     # 1 sigma shell: d = sqrt(D)
    if cut is not None:
        print(f"  CQR split at d = {sig} x sqrt({len(cov.location_)}) = {cut:.2f}: beyond on "
              f"{(cq.dist > cut).mean():.1%} of CQR days, {(te.dist > cut).mean():.1%} of scored days")
    for v, inputs in cfg["variants"].items():
        print(f"  fitting {v}: inputs {inputs}")
        preds = fit_predict(features(fit, inputs), fit.y.values, fit.basin.values,
                            [features(te, inputs)] + ([features(cq, inputs)] if cq is not None else []), m)
        add_band(v, preds[0])
        if cq is None:
            continue
        q_cq, y_cq = preds[1], cq.y.to_numpy()
        raw_cov = ((y_cq >= q_cq[:, 0]) & (y_cq <= q_cq[:, 1])).mean()
        for mode in cq_cfg["modes"]:
            c_lo, c_hi = cqr_correction(q_cq, y_cq, mode, alpha)
            name = f"{v}_cqr" if mode == "per_edge" else f"{v}_cqr_sym"
            add_band(name, np.column_stack([preds[0][:, 0] - c_lo, preds[0][:, 1] + c_hi]))
            names.append(name)
            corr.append({"variant": v, "mode": mode, "class": "all", "n_cqr_basins": cq.basin.nunique(),
                         "n_cqr_days": len(cq), "Q_lo": c_lo, "Q_hi": c_hi, "uncorrected_cqr_coverage": raw_cov})
            print(f"    CQR {mode}: uncorrected coverage on the CQR days {raw_cov:.3f}; Q_lo {c_lo:+.3f}, Q_hi {c_hi:+.3f}")
        if cut is not None:                       # Mondrian CQR: separate per-edge correction inside / beyond cut
            q_te, c_cq, c_te = preds[0].copy(), cq.dist.values > cut, te.dist.values > cut
            for c, lbl in ((False, "inside"), (True, "beyond")):
                qc, yc = q_cq[c_cq == c], y_cq[c_cq == c]
                c_lo, c_hi = cqr_correction(qc, yc, "per_edge", alpha)
                q_te[c_te == c, 0] -= c_lo
                q_te[c_te == c, 1] += c_hi
                raw_c = ((yc >= qc[:, 0]) & (yc <= qc[:, 1])).mean()
                corr.append({"variant": v, "mode": "per_edge_split", "class": f"{lbl} {cut:.2f}",
                             "n_cqr_basins": cq.basin[c_cq == c].nunique(), "n_cqr_days": len(yc), "Q_lo": c_lo,
                             "Q_hi": c_hi, "uncorrected_cqr_coverage": raw_c})
                print(f"    CQR split, {lbl} d = {cut:.2f}: {len(yc):,} days, uncorrected coverage {raw_c:.3f}; "
                      f"Q_lo {c_lo:+.3f}, Q_hi {c_hi:+.3f}")
            add_band(f"{v}_cqr_split", q_te)
            names.append(f"{v}_cqr_split")
    if corr:
        pd.DataFrame(corr).to_csv(out / "cqr_corrections.csv", index=False)

    res = score(te, names, m["quantiles"], cfg["extreme_percentiles"], cut)
    res.to_csv(out / "scores.csv", index=False)
    te.drop(columns="y").to_pickle(out / "eval_bands.pkl")
    fit.drop(columns="y").to_pickle(out / "fit_days.pkl")
    if cq is not None:
        cq.drop(columns="y").to_pickle(out / "cqr_days.pkl")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print("\n" + res.pivot_table(index=["group", "n_days"], columns="variant", sort=False,
                                     values=["interval_score", "coverage", "width"]).to_string())
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
