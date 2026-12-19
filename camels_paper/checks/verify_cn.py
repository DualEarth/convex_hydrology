"""Check that the saved states are the LSTM cell states, by recomputing them from the trained weights.

Usage:
    python checks/verify_cn.py <run_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from neuralhydrology.utils.config import Config
from neuralhydrology.modelzoo import get_model
from neuralhydrology.datasetzoo import get_dataset
from neuralhydrology.datautils.utils import load_scaler

RUN = Path(sys.argv[1])
EPOCH, N = 10, 8

cfg = Config(RUN / "config.yml")
cfg.update_config({"device": "cpu"})
model = get_model(cfg).eval()
model.load_state_dict(torch.load(RUN / f"model_epoch{EPOCH:03d}.pt", map_location="cpu"))
basin = [b.strip() for b in open(cfg.test_basin_file) if b.strip()][0]
ds = get_dataset(cfg=cfg, is_train=False, period="test", basin=basin, scaler=load_scaler(RUN))
batch = next(iter(DataLoader(ds, batch_size=N, shuffle=False, collate_fn=ds.collate_fn)))
batch = model.pre_model_hook(batch, is_train=False)

with torch.no_grad():
    pred = model(batch)
    c_nh, h_nh = pred["c_n"][:, 0], pred["h_n"][:, 0]                 # [N, 256]

    # 1. manual LSTM recurrence from the trained weights (PyTorch gate order i, f, g, o)
    x = model.embedding_net(batch)                                    # [seq, N, in]
    L, H = model.lstm, cfg.hidden_size
    h = torch.zeros(N, H); c = torch.zeros(N, H)
    for x_t in x:
        z = x_t @ L.weight_ih_l0.T + L.bias_ih_l0 + h @ L.weight_hh_l0.T + L.bias_hh_l0
        i, f, g, o = z.split(H, dim=1)
        i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
        c = f * c + i * g
        h = o * torch.tanh(c)
    print(f"basin {basin}, {N} samples, seq {x.shape[0]} days")
    print(f"1. manual recurrence vs pred['c_n']: max |diff| {(c - c_nh).abs().max():.2e}; "
          f"vs pred['h_n']: {(h - h_nh).abs().max():.2e}")

    # 2. identity h = o * tanh(c) holds for the cell state, fails for other candidates
    print(f"2. |h_n - o*tanh(c_n)| {(h_nh - o * torch.tanh(c_nh)).abs().max():.2e}  "
          f"(control, c_n replaced by h_n: {(h_nh - o * torch.tanh(h_nh)).abs().max():.2e})")
    print(f"   ranges: c_n [{c_nh.min():.2f}, {c_nh.max():.2f}] (unbounded), "
          f"h_n [{h_nh.min():.2f}, {h_nh.max():.2f}] (inside -1..1)")
    print(f"   h_n == last step of lstm_output: {(h_nh - pred['lstm_output'][:, -1]).abs().max():.2e}")

# 3. saved states of evaluate_and_extract.py for this basin, first N test days (matched by date)
d = np.load(RUN / "lstm_predictions" / f"test_basins_1980_1999_cn_epoch{EPOCH:03d}.npz", allow_pickle=True)
days = pd.to_datetime(np.asarray(batch["date"])[:, -1]).normalize()
first = cfg.test_start_date[0] if isinstance(cfg.test_start_date, (list, tuple)) else cfg.test_start_date
mine = (d["basin"].astype(str) == basin) & (pd.to_datetime(d["date"]) >= pd.Timestamp(first))
assert (pd.to_datetime(d["date"][mine][:N]) == days).all(), "saved days do not line up with the batch"
full = torch.from_numpy(d["z"][mine])
saved = full[:N]
print(f"3. saved npz states {tuple(saved.shape)} vs recomputed c_n: max |diff| {(saved - c_nh).abs().max():.2e}")

rel = ((saved - c_nh).norm(dim=1) / c_nh.norm(dim=1)).max()
shift = ((full[1:N + 1] - c_nh).norm(dim=1) / c_nh.norm(dim=1)).max()
print(f"   relative diff (same day) {rel:.1e} | saved shifted by one day: {shift:.1e} | saved rows {full.shape[0]} = test days {len(ds)}")
if torch.cuda.is_available():
    mg = model.to("cuda")
    bg = {k: ({kk: vv.to("cuda") for kk, vv in v.items()} if isinstance(v, dict) else v.to("cuda") if torch.is_tensor(v) else v) for k, v in batch.items()}
    with torch.no_grad():
        cg = mg(bg)["c_n"][:, 0].cpu()
    print(f"   GPU recompute vs saved: {(cg - saved).abs().max():.2e} | GPU vs CPU: {(cg - c_nh).abs().max():.2e}")
