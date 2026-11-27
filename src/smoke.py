"""Smoke test for train.py's pieces (plan: train.py task).

Trains the teacher-sized model on the same two batches of 128 real training records at a
constant learning rate of 0.001 for 300 steps. The training loss should fall close to 0
(below about 0.1); if it does not, something in the data, model or loss is broken.
    python src/smoke.py            # about a minute on a Mac GPU, a few minutes on CPU
"""
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import ECGRows
from models import resnet1d_wang

data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
random.seed(0); np.random.seed(0); torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

meta = pd.read_csv(f"{data_dir}/meta.csv")
loader = DataLoader(ECGRows(data_dir, np.where(meta.strat_fold.values <= 8)[0]), batch_size=128, shuffle=True)
it = iter(loader)
batches = [tuple(t.to(device) for t in next(it)[:2]) for _ in range(2)]
model = resnet1d_wang(12).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=0.01)
model.train()
t0 = time.time()
for step in range(steps):
    x, y = batches[step % 2]
    loss = F.binary_cross_entropy_with_logits(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 50 == 0 or step == steps - 1:
        print(f"step {step:3d}  training loss {loss.item():.4f}  ({time.time() - t0:.0f}s on {device})", flush=True)
print("PASS: the model can fit two batches" if loss.item() < 0.1 else
      "FAIL: training loss stayed above 0.1; check the labels, the input normalization and the loss")
