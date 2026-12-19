"""Fit a PCA to the training cell states and apply it to every split.

Reads the cell states saved by evaluate_and_extract.py and writes <split>_pca<dims>_epochNNN.npz,
plus the fitted PCA, to <run_dir>/lstm_predictions.

Usage:
    python fit_pca.py <run_dir> [--dims 7] [--epoch 10]
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

CHUNK = 500_000          # rows per transform block (keeps memory low on the ~2 GB test file)


def project(pca, z):
    out = np.full((len(z), pca.n_components_), np.nan, dtype=np.float32)
    for i in range(0, len(z), CHUNK):
        block = z[i:i + CHUNK].astype(np.float64)
        ok = np.isfinite(block).all(axis=1)
        out[i:i + CHUNK][ok] = pca.transform(block[ok]).astype(np.float32)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--dims", type=int, default=7)
    p.add_argument("--epoch", type=int, default=None, help="default: latest model_epochNNN.pt")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <run>/lstm_predictions")
    a = p.parse_args()

    run = a.run_dir.resolve()
    epoch = a.epoch or max(int(f.stem.removeprefix("model_epoch")) for f in run.glob("model_epoch*.pt"))
    src = run / "lstm_predictions"
    out_dir = (a.out_dir or src).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"pca{a.dims}"

    fit_file = src / f"train_basins_trainperiod_cn_epoch{epoch:03d}.npz"
    z = np.load(fit_file, allow_pickle=True)["z"].astype(np.float64)
    z = z[np.isfinite(z).all(axis=1)]
    pca = PCA(n_components=a.dims).fit(z)
    print(f"Run {run.name}, epoch {epoch}: PCA-{a.dims} fit on {fit_file.name} ({len(z):,} rows x {z.shape[1]}D), "
          f"explained variance {pca.explained_variance_ratio_.sum():.1%} "
          f"({', '.join(f'{v:.1%}' for v in pca.explained_variance_ratio_)})")
    del z
    model = out_dir / f"{tag}_model_epoch{epoch:03d}.npz"
    np.savez(model, mean=pca.mean_, components=pca.components_, explained_variance=pca.explained_variance_,
             explained_variance_ratio=pca.explained_variance_ratio_, fit_file=fit_file.name,
             n_fit_rows=pca.n_samples_, script="fit_pca.py")
    print(f"  model -> {model}")

    for f in sorted(src.glob(f"*_cn_epoch{epoch:03d}.npz")):
        d = np.load(f, allow_pickle=True)
        zp = project(pca, d["z"])
        path = out_dir / f.name.replace("_cn_", f"_{tag}_")
        np.savez(path, basin=d["basin"], date=d["date"], z=zp, sim=d["sim"], obs=d["obs"])
        print(f"  {f.name}: {len(zp):,} rows ({int(np.isnan(zp).any(axis=1).sum()):,} NaN) -> {path.name}")


if __name__ == "__main__":
    main()
