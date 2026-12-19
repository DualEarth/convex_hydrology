"""Check the inputs of hull_analysis.py: state dimensions, test basins and NSE values.

Usage:
    python checks/check_hull_inputs.py --section hull_analysis_k528_pca7_mean
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paper_scripts"))
import hull_analysis as H     # noqa: E402  (reads --section at import)


def main():
    train, basin_data, nse_map = H.load_extracted()
    m = pd.read_csv(H.NSE_FILE, dtype={H.CFG["nse_basin_col"]: str}).set_index(H.CFG["nse_basin_col"])
    m = m[H.CFG["nse_score_col"]]
    diff = max(abs(nse_map[b] - m[b]) for b in basin_data)
    print(f"train cloud {train.shape}, test basins {len(basin_data)}, rows per basin "
          f"{min(len(v) for v in basin_data.values())}..{max(len(v) for v in basin_data.values())}")
    print(f"NSE vs {H.NSE_FILE.name}: max |diff| {diff:.1e}; basins with NSE > {H.CFG['nse_min_filter']}: "
          f"{sum(nse_map[b] > H.CFG['nse_min_filter'] for b in basin_data)}")


if __name__ == "__main__":
    main()
