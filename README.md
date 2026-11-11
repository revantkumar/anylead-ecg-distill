# From Smartwatch to Hospital ECG: Distilling a 12-Lead Teacher into One Classifier for Four Lead Sets

Stanford CS230 (Fall 2026) project by Revant Kumar and Praphull Kumar.

One ECG classifier for four lead sets (lead I; I + II; I + II + V2; all 12), trained on PTB-XL v1.0.3
with a random lead set per record and a frozen 12-lead teacher. The full plan, with every number to
check against, is the team's "ECG project plan" doc.

## Repo layout

```
data/       PTB-XL and the cached arrays (git-ignored; build them with prepare_data.py)
figures/    plots for the report and poster
results/    one folder per run: config, checkpoints, fold-9 and fold-10 logits (git-ignored)
src/
  prepare_data.py   labels, folds, meta.csv, X.npy, normalization stats (checks every count)
  plot_classes.py   class counts and classes per ECG
  models.py         resnet1d_wang ported to PyTorch (python src/models.py checks shapes)
  datasets.py       dataset and lead masks (python src/datasets.py data checks the masks)
  losses.py         distill_loss (python src/losses.py runs the plan's checks)
  train.py          one script for every run: teacher, specialist, distilled, any-lead
  cache_teacher.py  the frozen teacher's logits for every record, read by every distilled run
  smoke.py          two-batch smoke test
  evaluate.py       macro-AUC, per-class AUC and AP from saved predictions; picks sweep winners
  plot_gap.py       the lead-reduction gap figure (fold 10, E1 and E2)
```

## Setup and checks on a Mac

Run these in Terminal from the repo folder (`cd ~/GitRepos/anylead-ecg-distill`).

**1. Python environment.** Use Python 3.13 (the version the code was tested on; 3.12 and 3.14 also
work). Python 3.15 does not work: PyTorch 2.14.1 has no build for it. PyTorch's Mac build also needs
macOS 14 or newer (check with `sw_vers -productVersion`).

```bash
pyenv install 3.13                 # one time, a few minutes; skip if `pyenv versions` already lists a 3.13
"$(pyenv root)/versions/$(pyenv latest 3.13)/bin/python3" -m venv .venv
source .venv/bin/activate          # do this in every new Terminal window
python --version                   # should print Python 3.13.x
pip install -r requirements.txt
```

Without pyenv: `brew install python@3.13`, then `python3.13 -m venv .venv` in place of the second line.

**2. Download PTB-XL v1.0.3** (1.7 GB zip, 3.0 GB unzipped, PhysioNet, CC BY 4.0). Leave about 6 GB
free: the zip, the unzipped files and the 1 GB `X.npy`.

```bash
mkdir -p data/raw && cd data/raw
curl -L --fail -o ptbxl.zip https://physionet.org/content/ptb-xl/get-zip/1.0.3/
ls -lh ptbxl.zip                   # should be about 1.7G; if it is only a few KB, download it in the browser
unzip -q ptbxl.zip && rm ptbxl.zip
cd ../..
```

If the download stops partway, rerun the `curl` line with `-C -` added to pick up where it stopped.

**3. Build the cached dataset** (a few minutes). Every line it prints should say OK.

```bash
python src/prepare_data.py --raw data/raw --out data
python src/plot_classes.py          # saves figures/class_counts.png
```

**4. Check the model, the loss and the masks**

```bash
python src/models.py                # output (4, 5); 473,349 and 484,101 parameters
python src/losses.py
python src/datasets.py data         # L1 input nonzero only in channels 0 and 12
```

**5. Smoke test, then a two-minute training test**

```bash
python src/smoke.py                 # should end with PASS
python src/train.py --run test_teacher --kind teacher --epochs 2 --n_train 512
```

The Mac's GPU (PyTorch's `mps` device) is used automatically: about 10 seconds per teacher epoch and
15 per any-lead epoch.

## Teacher and specialists (E1 and E2)

**1. Train E1 and E2 seed 0** (about 25 minutes on the Mac; `caffeinate -i` keeps it awake)

```bash
caffeinate -i sh -c '
python src/train.py --run E1_s0 --kind teacher --seed 0;
for lr in 0.003 0.01 0.03; do python src/train.py --run E2_L1_lr${lr}_s0 --kind specialist --lead_set L1 --max_lr $lr --seed 0; done;
python src/train.py --run E2_L2_s0 --kind specialist --lead_set L2 --seed 0;
python src/train.py --run E2_L3_s0 --kind specialist --lead_set L3 --seed 0'
```

**2. Pick the L1 learning rate** by fold-9 macro-AUC (never fold 10); the winner is copied to `E2_L1_s0`

```bash
python src/evaluate.py --pick E2_L1_lr0.003_s0 E2_L1_lr0.01_s0 E2_L1_lr0.03_s0 --as E2_L1_s0
```

**3. Score on fold 9, then draw the gap figure on fold 10** (finished runs only)

```bash
python src/evaluate.py E1_s0 E2_L1_s0 E2_L2_s0 E2_L3_s0    # E1 should reach about 0.91 or more
python src/plot_gap.py                                      # saves figures/gap_fold10_s0.png and .csv
```

## Distillation check

**1. Cache the teacher's logits** (under a minute). It should end with PASS.

```bash
python src/cache_teacher.py         # saves data/teacher_logits_s0.npy from E1_s0
```

It also prints how confident the teacher is on its training folds 1 to 8 compared with fold 9.

**2. Two-epoch test of a distilled 1-lead run** (under a minute), then delete it

```bash
python src/train.py --run test_distill --kind specialist --lead_set L1 --alpha 0.7 --T 2 --teacher_logits data/teacher_logits_s0.npy --epochs 2
rm -r results/test_distill
```

Each epoch line should show `"kl"` as a number, not `null`, and it should fall from epoch 0 to
epoch 1. With the teacher on, the loss stays well above 0, because the teacher term includes the
teacher's own uncertainty. Watch `"kl"` instead.

## Naming runs

`<experiment>_<lead set or setting>_s<seed>`, for example `E1_s0`, `E2_L2_s1`, `E2_L1_lr0.03_s0`,
`E3_a0.7_T2_s0`, `E5_s1`. Each sweep winner's folder is copied to `E2_L1_s0` or `E3_s0`
(`evaluate.py --pick` does this).

## Credits

- Data: PTB-XL v1.0.3 (Wagner et al., PhysioNet, 2022; CC BY 4.0). Cite the dataset, the
  Scientific Data paper and the standard PhysioNet citation.
- Model: ported from the PTB-XL benchmark (Strodthoff et al., 2021,
  github.com/helme/ecg_ptbxl_benchmarking, GPL-3.0). If you publish code that copies it, release
  that code under GPL-3.0 too.
