"""Build the cached dataset from PTB-XL v1.0.3 (plan: Data pipeline, steps 2-6).

Run once, from the repo folder:
    python src/prepare_data.py --raw data/raw --out data

--raw is the unzipped PTB-XL folder (the one holding ptbxl_database.csv,
scp_statements.csv and records100/); if you point at its parent, the script
finds it. Takes a few minutes. Writes:
    data/X.npy            raw 100 Hz signals in mV, float32, (21,388, 1,000, 12)
    data/meta.csv         one row per X.npy row: ecg_id, patient_id, strat_fold,
                          NORM, MI, STTC, CD, HYP, IMI, ASMI (0 or 1)
    data/norm_stats.npz   mean and std, each (12,), per lead over folds 1-8
    data/label_counts.json  counts used by plot_classes.py
and prints every count the plan lists, marked OK or MISMATCH.
"""
import argparse
import ast
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import wfdb

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
# Lead order in the header files (upper case). Positions 0, 1 and 7 are I, II and V2.
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Numbers the plan states (Data pipeline and MI deep dive). The script checks each one.
EXPECTED = {
    "all ECGs": 21799, "patients": 18869, "dropped (no class)": 411,
    "dropped in folds 1-8": 334, "dropped in fold 9": 37, "dropped in fold 10": 40,
    "kept": 21388, "train (folds 1-8)": 17084, "validation (fold 9)": 2146, "test (fold 10)": 2158,
    "ECGs with one class": 16244, "ECGs with two or more": 5144,
    "NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649,
    "fold-10 IMI": 267, "fold-10 ASMI": 234, "fold-10 IMI and ASMI": 55, "fold-10 labeled, no MI": 1608,
}


def find_raw(path):
    """Return the folder that holds ptbxl_database.csv (path itself or one level down)."""
    if os.path.exists(os.path.join(path, "ptbxl_database.csv")):
        return path
    hits = glob.glob(os.path.join(path, "*", "ptbxl_database.csv"))
    if len(hits) == 1:
        return os.path.dirname(hits[0])
    raise SystemExit(f"Could not find ptbxl_database.csv in {path} or one level below it")


def check(name, value):
    ok = EXPECTED.get(name) == value
    print(f"  {'OK      ' if ok else 'MISMATCH'} {name}: {value:,}" + ("" if ok else f" (expected {EXPECTED[name]:,})"))
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, help="unzipped PTB-XL folder, or its parent")
    p.add_argument("--out", default="data")
    a = p.parse_args()
    raw = find_raw(a.raw)
    os.makedirs(a.out, exist_ok=True)

    # 1. Metadata and the code -> superclass map ("keep codes marked diagnostic == 1")
    db = pd.read_csv(os.path.join(raw, "ptbxl_database.csv"), index_col="ecg_id")
    db.scp_codes = db.scp_codes.apply(ast.literal_eval)   # a dictionary stored as text
    scp = pd.read_csv(os.path.join(raw, "scp_statements.csv"), index_col=0)
    diag = scp[scp.diagnostic == 1].diagnostic_class.to_dict()
    print(f"{len(diag)} diagnostic codes map to {sorted(set(diag.values()))}")

    # 2. Labels: every diagnostic code counts, whatever its likelihood value
    classes = db.scp_codes.apply(lambda codes: {diag[c] for c in codes if c in diag})
    n_classes = classes.apply(len)
    drop = (n_classes == 0).values
    fold = db.strat_fold.values
    keep = db[~drop]
    print("Checks against the expected counts:")
    results = [
        check("all ECGs", len(db)), check("patients", db.patient_id.nunique()),
        check("dropped (no class)", int(drop.sum())),
        check("dropped in folds 1-8", int((drop & (fold <= 8)).sum())),
        check("dropped in fold 9", int((drop & (fold == 9)).sum())),
        check("dropped in fold 10", int((drop & (fold == 10)).sum())),
        check("kept", len(keep)),
        check("train (folds 1-8)", int((keep.strat_fold <= 8).sum())),
        check("validation (fold 9)", int((keep.strat_fold == 9).sum())),
        check("test (fold 10)", int((keep.strat_fold == 10).sum())),
        check("ECGs with one class", int((n_classes == 1).sum())),
        check("ECGs with two or more", int((n_classes >= 2).sum())),
    ]

    # 3. meta.csv, in the same row order as X.npy (ecg_id order)
    meta = pd.DataFrame({"ecg_id": keep.index.values,
                         "patient_id": keep.patient_id.astype(int).values,
                         "strat_fold": keep.strat_fold.values})
    for c in CLASSES:
        meta[c] = classes[~drop].apply(lambda s, c=c: int(c in s)).values
        results.append(check(c, int(meta[c].sum())))
    meta["IMI"] = keep.scp_codes.apply(lambda d: int("IMI" in d)).values
    meta["ASMI"] = keep.scp_codes.apply(lambda d: int("ASMI" in d)).values
    f10 = meta[meta.strat_fold == 10]
    results += [check("fold-10 IMI", int(f10.IMI.sum())), check("fold-10 ASMI", int(f10.ASMI.sum())),
                check("fold-10 IMI and ASMI", int((f10.IMI & f10.ASMI).sum())),
                check("fold-10 labeled, no MI", int((f10.MI == 0).sum()))]
    spans = int((meta.groupby("patient_id").strat_fold.nunique() > 1).sum())
    print(f"  {'OK      ' if spans == 0 else 'MISMATCH'} patients in more than one fold: {spans}")
    meta.to_csv(os.path.join(a.out, "meta.csv"), index=False)
    hist = {"0": int((n_classes == 0).sum()), "1": int((n_classes == 1).sum()), "2+": int((n_classes >= 2).sum())}
    json.dump({"per_class": {c: int(meta[c].sum()) for c in CLASSES}, "classes_per_ecg": hist},
              open(os.path.join(a.out, "label_counts.json"), "w"), indent=1)
    if not all(results):
        print("Some counts differ from the expected ones. Check the label step before going on.")

    # 4. Signals: read the 100 Hz files once, cast to float32, never re-read
    n = len(meta)
    X = np.lib.format.open_memmap(os.path.join(a.out, "X.npy"), mode="w+", dtype=np.float32, shape=(n, 1000, 12))
    t0 = time.time()
    for i, rel in enumerate(keep.filename_lr.values):
        signal, info = wfdb.rdsamp(os.path.join(raw, rel))
        if info["sig_name"] != LEADS or signal.shape != (1000, 12):
            raise SystemExit(f"Unexpected lead order or shape in {rel}: {info['sig_name']} {signal.shape}")
        X[i] = signal.astype(np.float32)            # wfdb returns float64
        if (i + 1) % 2000 == 0 or i + 1 == n:
            print(f"  read {i + 1:,}/{n:,} records ({time.time() - t0:.0f}s)", flush=True)
    X.flush()
    print(f"X.npy {X.shape} {X.dtype}, {X.nbytes / 1e9:.2f} GB")

    # 5. Normalization stats: each lead's mean and std over every sample of folds 1-8
    train_rows = np.where(meta.strat_fold.values <= 8)[0]
    s1, s2, count = np.zeros(12), np.zeros(12), 0
    for s in range(0, len(train_rows), 2000):
        block = X[train_rows[s:s + 2000]].astype(np.float64)
        s1 += block.sum(axis=(0, 1))
        s2 += (block ** 2).sum(axis=(0, 1))
        count += block.shape[0] * block.shape[1]
    mean = s1 / count
    std = np.sqrt(s2 / count - mean ** 2)
    if (std == 0).any():
        raise SystemExit("A lead has standard deviation 0. Check the signals.")
    np.savez(os.path.join(a.out, "norm_stats.npz"), mean=mean.astype(np.float32), std=std.astype(np.float32))
    print("per-lead mean (mV):", np.round(mean, 4))
    print("per-lead std  (mV):", np.round(std, 4))
    print("Done.")


if __name__ == "__main__":
    main()
