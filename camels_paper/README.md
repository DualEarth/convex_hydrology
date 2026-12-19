# CAMELS-US paper code (k528 run)

Code for the within-basin state-distance analysis of a 256-cell LSTM on CAMELS-US.
Run every command from this folder (`camels_paper/`).

**Status:** work in progress. `quantile_bands.py` and `mondrian_conformal.py` are still under review.

## Setup

1. `pip install -r requirements.txt` (the paper run used neuralhydrology 1.12.0 and a CUDA GPU).
2. Put the CAMELS-US dataset in `data/CAMELS_US/`, including the Daymet, Maurer and NLDAS basin-mean forcings.

Model states and outputs are written to `runs/`. Neither folder is tracked by git.

## Basins

The 531 basins of Kratzert et al. (2019) minus three whose CAMELS Maurer file has a malformed header
(02108000, 05120500, 09492400): 264 training, 34 validation and 230 test basins, in `basins/`.

| Period | Dates |
|---|---|
| Training | Oct 1999 - Sep 2008 |
| Validation | Oct 1980 - Sep 1989 |
| Test | Oct 1989 - Sep 1999 |

## Run order

`<run>` is the run folder that step 1 creates in `runs/`. Put its name in `config.yaml` before step 4.

| Step | Command | Purpose |
|---|---|---|
| 1 | `python run_training.py runoff_10ep_k528_h256.yml` | Train the LSTM (10 epochs) |
| 2 | `python evaluate_and_extract.py <run> --splits train test calibration valid` | Test NSE and daily cell states |
| 3 | `python fit_pca.py <run>` | Seven-component PCA of the states |
| 4 | `python paper_scripts/probe_basin_id.py --section probe_basin_id_paper_k528` | Basin identity in the states |
| 5 | `python paper_scripts/hull_analysis.py --section hull_analysis_k528_pca7_mean` | Hull and distance metrics vs. NSE |
| 6 | `python paper_scripts/perday_roll.py --section perday_roll_k528` | Rolling performance vs. state distance |
| 7 | `python paper_scripts/quantile_bands.py --section quantile_bands_k528` | Prediction intervals |
| 8 | `python paper_scripts/mondrian_conformal.py --section mondrian_conformal_k528` | Conformal baseline (needs step 7) |

The states need a lot of disk space: expect several GB per run.

## Checks

- `python checks/verify_cn.py <run>`: the saved states are the LSTM cell states
- `python checks/check_hull_inputs.py --section hull_analysis_k528_pca7_mean`: inputs of step 5
- `python checks/compare_npz.py <new.npz> <old.npz>`: row-by-row comparison of two state files

## Note on the intervals

Test-basin states are centred on each basin's own test-period mean. This uses weather inputs only, not observed
flow, but it does use the whole test period, so it is a retrospective setup and not a real-time forecast.
