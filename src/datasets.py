"""Dataset and lead masks (plan: Data pipeline steps 6-7, the training-step code, the cache paragraph).

Check the masks on real data (after prepare_data.py):
    python src/datasets.py data
"""
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
# Indices in PTB-XL's lead order: I=0, II=1, V2=7
LEAD_SETS = {"L1": [0], "L2": [0, 1], "L3": [0, 1, 7], "L12": list(range(12))}


def fixed_mask(name, batch_size, device="cpu"):
    """(batch, 12) 0/1 mask for one lead set, 1 = lead present."""
    m = torch.zeros(batch_size, 12, device=device)
    m[:, LEAD_SETS[name]] = 1.0
    return m


def random_masks(batch_size, device="cpu"):
    """One lead set per record, drawn uniformly from L1, L2, L3 and L12 (the plan's code)."""
    m = torch.zeros(batch_size, 12, device=device)
    for i in range(batch_size):
        m[i, LEAD_SETS[random.choice(list(LEAD_SETS))]] = 1.0
    return m


def student_input(x, m):
    """x: (batch, 12, 1000) normalized; m: (batch, 12) -> (batch, 24, 1000) = [x * m ; m]."""
    m = m[:, :, None]
    return torch.cat([x * m, m.expand_as(x)], dim=1)


class ECGRows(Dataset):
    """Returns (x, y, row): x (12, 1000) normalized, y (5,), and row = the record's X.npy row number.

    The row number (not the position inside `rows`) is what teacher_logits[idx] needs.
    """

    def __init__(self, data_dir, rows):
        self.X = np.load(f"{data_dir}/X.npy", mmap_mode="r")
        self.Y = pd.read_csv(f"{data_dir}/meta.csv")[CLASSES].values.astype(np.float32)
        stats = np.load(f"{data_dir}/norm_stats.npz")
        self.mean, self.std = stats["mean"], stats["std"]
        self.rows = np.asarray(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = int(self.rows[i])
        x = (np.asarray(self.X[r]) - self.mean) / self.std          # (1000, 12): normalize when loading
        return torch.from_numpy(x.T.astype(np.float32)), torch.from_numpy(self.Y[r]), r  # transpose, not reshape


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    meta = pd.read_csv(f"{data_dir}/meta.csv")
    ds = ECGRows(data_dir, np.where(meta.strat_fold.values <= 8)[0][:8])
    x = torch.stack([ds[i][0] for i in range(8)])
    for name in LEAD_SETS:
        xs = student_input(x, fixed_mask(name, 8))
        nonzero = [c for c in range(24) if xs[:, c].abs().sum() > 0]
        print(f"{name}: nonzero channels {nonzero}")
    xs = student_input(x, fixed_mask("L1", 8))
    nonzero = [c for c in range(24) if xs[:, c].abs().sum() > 0]
    print("OK       L1 input is nonzero only in channel 0 and channel 12" if nonzero == [0, 12]
          else f"MISMATCH L1 nonzero channels {nonzero}")
    random.seed(0)
    sizes = random_masks(20000).sum(1)
    print("random lead-set draws out of 20,000:",
          {k: int((sizes == len(v)).sum()) for k, v in LEAD_SETS.items()}, "(about 5,000 each)")
