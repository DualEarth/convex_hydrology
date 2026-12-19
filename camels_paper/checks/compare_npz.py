"""Compare two state files row by row (--sign aligns PCA component signs first).

Usage:
    python checks/compare_npz.py <new.npz> <old.npz> [--sign]
"""

import sys

import numpy as np


def main():
    new, old = (np.load(f, allow_pickle=True) for f in sys.argv[1:3])
    sign = "--sign" in sys.argv
    print(f"new {sys.argv[1]}\nold {sys.argv[2]}")
    print(f"  keys: {sorted(new.keys())} vs {sorted(old.keys())}")
    print(f"  rows {len(new['z']):,} vs {len(old['z']):,}; basins equal {np.array_equal(new['basin'], old['basin'])}; "
          f"dates equal {np.array_equal(new['date'], old['date'])}")
    zn, zo = new["z"].astype(np.float64), old["z"].astype(np.float64)
    nan_n, nan_o = np.isnan(zn).any(axis=1), np.isnan(zo).any(axis=1)
    print(f"  NaN rows {nan_n.sum():,} vs {nan_o.sum():,}; same pattern {np.array_equal(nan_n, nan_o)}")
    ok = ~nan_n & ~nan_o
    zn, zo = zn[ok], zo[ok]
    if sign:
        zn = zn * np.sign((zn * zo).sum(axis=0))
    rng = np.abs(zo).max(axis=0)
    rel = np.abs(zn - zo).max(axis=0) / rng
    corr = [np.corrcoef(zn[:, i], zo[:, i])[0, 1] for i in range(zo.shape[1])]
    print(f"  z: max |diff| / column range per column {np.array2string(rel, precision=6)}; min corr {min(corr):.8f}")
    for k in ("sim", "obs"):
        print(f"  {k}: max |diff| {np.nanmax(np.abs(new[k] - old[k])):.2e}")


if __name__ == "__main__":
    main()
