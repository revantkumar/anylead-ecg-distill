# From Smartwatch to Hospital ECG: Distilling a 12-Lead Teacher into One Classifier for Four Lead Sets

Stanford CS230 (Autumn 2026) project by Revant Kumar and Praphull Kumar.

One ECG classifier for four lead sets (lead I; I + II; I + II + V2; all 12), trained on PTB-XL v1.0.3
with a random lead set per record and a frozen 12-lead teacher. The final report describes the
method, settings and results. Code comments that cite "plan: <section>" refer to the team's working
plan, a private doc; the report covers the same ground.

## Repo layout

```
data/       PTB-XL and the cached arrays (git-ignored; build them with prepare_data.py)
figures/    plots for the report and poster
results/    one folder per run: config, history, checkpoints, fold-9 and fold-10 logits; only the
            text records are in git (config, history, picks, score and bootstrap tables, logs)
src/
  prepare_data.py   labels, folds, meta.csv, X.npy, normalization stats (checks every count)
  plot_classes.py   class counts and classes per ECG
  models.py         resnet1d_wang ported to PyTorch (python src/models.py checks shapes)
  datasets.py       dataset and lead masks (python src/datasets.py data checks the masks)
  losses.py         distill_loss (python src/losses.py runs its checks)
  train.py          one script for every run: teacher, specialist, distilled, any-lead
  cache_teacher.py  the frozen teacher's logits for every record, one file per teacher seed
  smoke.py          two-batch smoke test
  evaluate.py       scores saved predictions, picks tuning winners, runs the paired bootstrap
  plot_gap.py       the lead-reduction gap figure (fold 10, E1 and E2, seed 0; first drawn for the milestone)
  plot_results.py   the report's main figure, result and test tables, AP on lead I, MI by location, curves
  mi_cases.py       error analysis: the missed MI cases on lead I, their strips, the MI gain by location
  mi_gain.py        how the teacher's MI gain on lead I splits over the ECGs, and where on the beat E4 and E5 look
  mi_confirm.py     the preplanned fold-9 check of the two MI-gain findings
  extra_tests.py    corrected intervals, seeds 3-4 alone, tuning settings, curve rule, hypertrophy contrast
  plot_dataset.py   a normal ECG next to an inferior MI, and the fold split
  plot_method.py    the method diagram: one training step of the any-lead model with the teacher
  bn_check.py       the batch-norm check on fold 9 for any-lead runs (a diagnostic)
```

## Setup and checks on a Mac

Run these in Terminal from the repo folder. The code uses an NVIDIA GPU (CUDA) if there is one, then
the Mac's GPU (`mps`), then the CPU, so the commands also work on Linux; only `caffeinate`, which keeps
a Mac awake, is Mac-only.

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

**3. Build the cached dataset** (a few minutes). Every check line it prints should say OK.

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
rm -r results/test_teacher          # a check only, not one of the results
```

The Mac's GPU (PyTorch's `mps` device) is used automatically: about 10 seconds per teacher epoch and
11 to 12 per any-lead epoch.

## First runs: teacher and specialists (E1 and E2)

**1. Train the teacher's three seeds and E2 seed 0** (about 35 minutes on the Mac; `caffeinate -i` keeps
it awake)

```bash
caffeinate -i sh -c '
for s in 0 1 2; do python src/train.py --run E1_s$s --kind teacher --seed $s; done;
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

**2. Two-epoch test of a distilled lead I run** (under a minute), then delete it

```bash
python src/train.py --run test_distill --kind specialist --lead_set L1 --alpha 0.7 --T 2 --teacher_logits data/teacher_logits_s0.npy --epochs 2
rm -r results/test_distill
```

Each epoch line should show `"kl"` as a number, not `null`, and it should fall from epoch 0 to
epoch 1. With the teacher on, the loss stays well above 0, because the teacher term includes the
teacher's own uncertainty. Watch `"kl"` instead.

## Tuning and final runs

Every model except E6, which reuses E5's setting, tries nine settings on seed 0 and keeps the one
with the best fold-9 macro-AUC (never fold 10). The winner is copied to the seed-0 name, and seeds 1
and 2 train at the same setting.
Label-only models (E1, E2, E4) try learning rates 0.003, 0.01 and 0.03 with weight decays 0.001,
0.01 and 0.1. Models with the teacher (E3, E5) keep the setting of their label-only version (the L1
specialist, E4) and try alpha 0.5, 0.7 and 0.9 with T 1, 2 and 4. Student seed s learns from teacher
seed s. The any-lead models train for 80 epochs, all others for 20.

`train.py` skips any run whose folder already holds a run, so a block can be started again after a
crash and only the missing runs train. Lines saying `already holds a run ... Skipping it` are
expected. A run that stopped partway is continued with `--resume` on its own line. `train.py` also
refuses a student seed that does not match its teacher seed, and logits cached from an earlier teacher.

**0. Keep the first runs as tuning candidates** (seconds, once). They used learning rate 0.01 and
weight decay 0.01 (the L1 specialist also 0.003 and 0.03), so they count as those settings. The copies
of teacher seeds 1 and 2 keep them safe in case the teacher's setting changes. Their config.json files
predate the `--weight_decay` flag, so they do not record it; `train.py` fixed it at 0.01 then.

```bash
cp -R results/E1_s0 results/E1_lr0.01_wd0.01_s0
cp -R results/E1_s1 results/E1_lr0.01_wd0.01_s1
cp -R results/E1_s2 results/E1_lr0.01_wd0.01_s2
for lr in 0.003 0.01 0.03; do cp -R results/E2_L1_lr${lr}_s0 results/E2_L1_lr${lr}_wd0.01_s0; done
cp -R results/E2_L2_s0 results/E2_L2_lr0.01_wd0.01_s0
cp -R results/E2_L3_s0 results/E2_L3_lr0.01_wd0.01_s0
```

**1. Teacher and specialists, E1 and E2** (about 2.5 hours). The teacher goes first, since every
distilled run needs its cached logits. If the benchmark setting (learning rate 0.01, weight decay
0.01) wins for the teacher, seeds 1 and 2 already exist; otherwise they train again at the winner.
Each `cache_teacher.py` line should end with PASS.

```bash
caffeinate -i sh -c '
for lr in 0.003 0.01 0.03; do for wd in 0.001 0.01 0.1; do
  python src/train.py --run E1_lr${lr}_wd${wd}_s0 --kind teacher --seed 0 --max_lr $lr --weight_decay $wd;
done; done;
python src/evaluate.py --pick "E1_lr*_wd*_s0" --as E1_s0 --replace;
F=$(python src/evaluate.py --flags E1_s0);
if [ "$F" != "--max_lr 0.01 --weight_decay 0.01 --epochs 20" ]; then
  for s in 1 2; do python src/train.py --run E1_s$s --kind teacher --seed $s $F --overwrite; done;
fi;
for s in 0 1 2; do python src/cache_teacher.py --seed $s; done;
for S in L1 L2 L3; do
  for lr in 0.003 0.01 0.03; do for wd in 0.001 0.01 0.1; do
    python src/train.py --run E2_${S}_lr${lr}_wd${wd}_s0 --kind specialist --lead_set $S --seed 0 --max_lr $lr --weight_decay $wd;
  done; done;
  python src/evaluate.py --pick "E2_${S}_lr*_wd*_s0" --as E2_${S}_s0 --replace;
  F=$(python src/evaluate.py --flags E2_${S}_s0);
  for s in 1 2; do python src/train.py --run E2_${S}_s$s --kind specialist --lead_set $S --seed $s $F; done;
done'
```

**2. Distilled lead I student, E3** (about 45 minutes), at the L1 specialist's setting.

```bash
caffeinate -i sh -c '
F=$(python src/evaluate.py --flags E2_L1_s0);
for al in 0.5 0.7 0.9; do for T in 1 2 4; do
  python src/train.py --run E3_a${al}_T${T}_s0 --kind specialist --lead_set L1 --seed 0 $F --alpha $al --T $T --teacher_logits data/teacher_logits_s0.npy;
done; done;
python src/evaluate.py --pick "E3_a*_T*_s0" --as E3_s0;
F=$(python src/evaluate.py --flags E3_s0);
for s in 1 2; do python src/train.py --run E3_s$s --kind specialist --lead_set L1 --seed $s $F --teacher_logits data/teacher_logits_s$s.npy; done'
```

**3. Any-lead models, E4 and then E5** (about 6 hours). First train one E4 setting and check that 80
epochs are enough:

```bash
caffeinate -i python src/train.py --run E4_lr0.01_wd0.01_s0 --kind anylead --seed 0 --max_lr 0.01 --weight_decay 0.01 --epochs 80
python src/evaluate.py --curve E4_lr0.01_wd0.01_s0
```

The last two lines should say `flat` or `peaked earlier and fell` for the mean and for L1 (`--curve`
and history.json count epochs from 0; the figures count from 1). If either says `still rising`, stop
here and agree on a larger epoch count for E4, E5 and E6 before going on. Otherwise run the rest:

```bash
caffeinate -i sh -c '
for lr in 0.003 0.01 0.03; do for wd in 0.001 0.01 0.1; do
  python src/train.py --run E4_lr${lr}_wd${wd}_s0 --kind anylead --seed 0 --max_lr $lr --weight_decay $wd --epochs 80;
done; done;
python src/evaluate.py --pick "E4_lr*_wd*_s0" --as E4_s0;
F=$(python src/evaluate.py --flags E4_s0);
for s in 1 2; do python src/train.py --run E4_s$s --kind anylead --seed $s $F; done;
for al in 0.5 0.7 0.9; do for T in 1 2 4; do
  python src/train.py --run E5_a${al}_T${T}_s0 --kind anylead --seed 0 $F --alpha $al --T $T --teacher_logits data/teacher_logits_s0.npy;
done; done;
python src/evaluate.py --pick "E5_a*_T*_s0" --as E5_s0;
F=$(python src/evaluate.py --flags E5_s0);
for s in 1 2; do python src/train.py --run E5_s$s --kind anylead --seed $s $F --teacher_logits data/teacher_logits_s$s.npy; done'
```

**4. Mask ablation, E6** (about 16 minutes): E5's setting without the mask channels.

```bash
caffeinate -i python src/train.py --run E6_s0 --kind anylead_nomask --seed 0 $(python src/evaluate.py --flags E5_s0) --teacher_logits data/teacher_logits_s0.npy
```

**5. Test the hypotheses on fold 10** (a few minutes), only once every run above has finished. Each
`--bootstrap` line prints the difference with its 95% interval and adds a row to
`results/bootstrap_fold10.csv` (running a line again adds its row again; `plot_results.py` uses the
latest, or delete the file to start afresh). The first line scores the final seed-0 runs and writes
`results/scores_fold10.csv`. Then come H1 (the distilled student against the L1 specialist), H2 (the
any-lead model with the teacher against each specialist and the teacher, margin −0.01), H3 (the
teacher's effect on MI with lead I) and the mask ablation.

```bash
python src/evaluate.py E1_s0 E2_L1_s0 E2_L2_s0 E2_L3_s0 E3_s0 E4_s0 E5_s0 E6_s0 --fold 10
python src/evaluate.py --bootstrap E3 E2_L1 --set L1 --fold 10
for S in L1 L2 L3; do python src/evaluate.py --bootstrap E5 E2_$S --set $S --margin -0.01 --fold 10; done
python src/evaluate.py --bootstrap E5 E1 --set L12 --margin -0.01 --fold 10
python src/evaluate.py --bootstrap E5 E4 --set L1 --metric MI --fold 10
for S in L1 L2 L3 L12; do python src/evaluate.py --bootstrap E5 E6 --set $S --seeds 0 --fold 10; done
```

The MI types: inferior MI (IMI) should improve when lead II is added, and anteroseptal MI (ASMI)
when V2 is added. For the specialists and for each any-lead model:

```bash
python src/evaluate.py --bootstrap E2_L2 E2_L1 --set L2 --set_b L1 --metric IMI --fold 10
python src/evaluate.py --bootstrap E2_L3 E2_L2 --set L3 --set_b L2 --metric ASMI --fold 10
for M in E4 E5; do
  python src/evaluate.py --bootstrap $M $M --set L2 --set_b L1 --metric IMI --fold 10
  python src/evaluate.py --bootstrap $M $M --set L3 --set_b L2 --metric ASMI --fold 10
done
```

Each model's own interval on each lead set, for Figure 2(a) and Table 5 of the report:

```bash
python src/evaluate.py --bootstrap E1 --set L12 --fold 10
for S in L1 L2 L3; do python src/evaluate.py --bootstrap E2_$S --set $S --fold 10; done
python src/evaluate.py --bootstrap E3 --set L1 --fold 10
for M in E4 E5; do for S in L1 L2 L3 L12; do python src/evaluate.py --bootstrap $M --set $S --fold 10; done; done
for S in L1 L2 L3 L12; do python src/evaluate.py --bootstrap E6 --set $S --seeds 0 --fold 10; done
```

Reference and exploratory tests (a few minutes): E4 against the separate models, reported the same
way as E5 for reference, and the teacher's effect on the any-lead model (E5 minus E4) on every lead
set and class, which is exploratory. MI on lead I is H3, which the tests above already ran, so the
loop skips it.

```bash
for S in L1 L2 L3; do python src/evaluate.py --bootstrap E4 E2_$S --set $S --margin -0.01 --fold 10; done
python src/evaluate.py --bootstrap E4 E1 --set L12 --margin -0.01 --fold 10
for S in L1 L2 L3 L12; do
  python src/evaluate.py --bootstrap E5 E4 --set $S --fold 10
  for C in NORM MI STTC CD HYP; do
    [ "$S$C" = "L1MI" ] || python src/evaluate.py --bootstrap E5 E4 --set $S --metric $C --fold 10
  done
done
```

**6. Two more seeds, a check made afterwards** (about 1.5 hours). Seeds 3 and 4 of every model except
E6 (the mask ablation, seed 0 only) train at the setting seed 0 uses, and H1, H2 and H3 are tested
again on all five seeds. The fold-10 results were already known when this was decided, so it is
reported apart from the planned tests: its rows go to `results/bootstrap_fold10_5seeds.csv`, and
`bootstrap_fold10.csv` stays as it was.

```bash
caffeinate -i sh -c '
export PYTHONUNBUFFERED=1;
for s in 3 4; do
  python src/train.py --run E1_s$s --kind teacher --seed $s $(python src/evaluate.py --flags E1_s0);
  python src/cache_teacher.py --seed $s;
done;
for s in 3 4; do
  python src/train.py --run E4_s$s --kind anylead --seed $s $(python src/evaluate.py --flags E4_s0);
  python src/train.py --run E5_s$s --kind anylead --seed $s $(python src/evaluate.py --flags E5_s0) --teacher_logits data/teacher_logits_s$s.npy;
done;
for s in 3 4; do
  python src/train.py --run E3_s$s --kind specialist --lead_set L1 --seed $s $(python src/evaluate.py --flags E3_s0) --teacher_logits data/teacher_logits_s$s.npy;
  for S in L1 L2 L3; do python src/train.py --run E2_${S}_s$s --kind specialist --lead_set $S --seed $s $(python src/evaluate.py --flags E2_${S}_s0); done;
done' 2>&1 | tee results/log_step6.txt
```

```bash
sh -c '
B="--seeds 0 1 2 3 4 --csv results/bootstrap_fold10_5seeds.csv --fold 10";
python src/evaluate.py --bootstrap E3 E2_L1 --set L1 $B;
for S in L1 L2 L3; do python src/evaluate.py --bootstrap E5 E2_$S --set $S --margin -0.01 $B; done;
python src/evaluate.py --bootstrap E5 E1 --set L12 --margin -0.01 $B;
python src/evaluate.py --bootstrap E5 E4 --set L1 --metric MI $B' 2>&1 | tee results/log_step6_tests.txt
```

## Figures, tables and error analysis

Run these after step 5, and the three marked "after step 6" once step 6 is done. Most use the
finished runs, whose predictions and checkpoints are not in git, so a new reader must train them
first; retraining, on `mps` or any other device, gives close but not bit-identical numbers.
`plot_method.py`, `plot_classes.py` and `plot_dataset.py` need no runs. The first command, `evaluate.py`, rewrites
results/scores_fold9.csv for the final seed-0 runs, and the rest write to figures/ (the two
`mi_gain.py` runs with `--seeds` to folders inside it), except that `bn_check.py` writes
results/bn_check_fold9.csv and `mi_confirm.py` saves its fold-9 resamples in results/ on its first
run.

```bash
python src/evaluate.py E1_s0 E2_L1_s0 E2_L2_s0 E2_L3_s0 E3_s0 E4_s0 E5_s0 E6_s0   # fold-9 scores, final runs
python src/plot_results.py             # main figure, result, test and per-class tables, AP on lead I, MI by location, curves
python src/mi_cases.py                 # the 10 MI ECGs that E5 scores lowest on lead I, and the MI gain by location
python src/mi_cases.py --strip 2627 --window 1:4.5 --mark "III:1.37:Q wave" --mark "III:2.18:Q wave" \
  --mark "aVF:1.37:q wave"             # the report's strip, annotated (replaces the plain one)
python src/mi_gain.py --saliency       # how the teacher's MI gain on lead I splits over the ECGs (a few minutes)
python src/mi_gain.py --seeds 3 4 --saliency --out figures/seeds34   # the same on seeds 3-4 alone (after step 6)
python src/mi_gain.py --seeds 0 1 2 3 4 --out figures/seeds01234     # the split on all five seeds (after step 6)
python src/mi_confirm.py               # the preplanned fold-9 check of the two MI-gain findings
python src/extra_tests.py              # corrected intervals, seeds 3-4 alone, settings, curve rule, hypertrophy (after step 6)
python src/plot_dataset.py             # a normal ECG next to an inferior MI, and the fold split
python src/plot_method.py              # the method diagram (figures/method.pdf and .png)
python src/plot_gap.py                 # the lead-reduction gap figure, from the final seed-0 runs
python src/plot_classes.py             # class counts and classes per ECG
python src/bn_check.py E4_s0 E5_s0     # the batch-norm check on fold 9, a diagnostic (about 2 minutes)
```

Where the report's figures and tables come from:

- Figure 1 is figures/method.pdf (`plot_method.py`).
- Figures 2, 4 and 6 and Tables 2, 5 and 6 come from `plot_results.py` (results_main.png,
  mi_location.png, training_curves.png, results_table.csv and per_class.csv).
- Table 1's chosen settings, and the fold-9 score of every setting in each grid, are in each
  seed-0 run's results/<run>/picked.json (`evaluate.py --pick`), and `evaluate.py --flags <run>`
  prints a run's setting.
- Table 3 joins figures/tests.csv (`plot_results.py`) with the corrected and five-seed intervals in
  figures/extra_tests.csv (`extra_tests.py`). The L3 lower end, printed there as -0.0000, is
  -0.000006 and is given as -0.00001.
- Table 4 is the best fold-9 score in each run's results/<run>/history.json, which
  `evaluate.py --curve <run>` prints by epoch.
- Table 7 comes from figures/mi_gain_contrasts.csv, the same file in figures/seeds34 and
  figures/seeds01234 (`mi_gain.py`), and figures/mi_confirm_fold9.csv (`mi_confirm.py`).
- Figure 3 is figures/ecg_normal_vs_imi.png (`plot_dataset.py`) and Figure 5 is
  figures/mi_strip_2627.png (the annotated `mi_cases.py` command).
- The MI flag rates, false-alarm thresholds and the ten lowest-scored MIs are in
  figures/mi_by_location.csv, figures/mi_thresholds.csv and figures/mi_cases.csv (`mi_cases.py`),
  with the reason for each miss, written by hand, in figures/mi_case_tags.csv.
- The appendix's post hoc checks are in figures/extra_settings.csv and figures/extra_tests.csv, and
  its mask-ablation intervals in figures/tests.csv. The training checks use history.json and
  figures/extra_curves.csv, and the batch-norm check is results/bn_check_fold9.csv (`bn_check.py`).

`mi_cases.py` draws all ten cases in one figure and one case as its own strip. To annotate a strip, as
the second `mi_cases.py` command does for the report, name the case (`--strip`), choose a few seconds
(`--window`) and mark what you see, as lead, time in seconds and text (`--mark`).

The files results/log_step*.txt hold the printed output of steps 1 to 6 of the tuning and final runs,
except the `--curve` check of step 3, which `python src/evaluate.py --curve E4_lr0.01_wd0.01_s0`
reprints from the committed history.json.
The end of log_step5_extra.txt holds part of the figures block's output: `plot_results.py` and
`mi_cases.py`, rerun with the committed code, then `plot_dataset.py` and `bn_check.py`.

`figures/mi_case_tags.csv` holds the likely reason for each of the ten misses, decided by looking at
the strips with the reports: location, weak label, or hard even with 12 leads. It is written by hand,
so `mi_cases.py` never overwrites it.

`mi_gain.py` splits H3's gain (E5 minus E4, MI on lead I) exactly over the fold-10 ECGs, by groups
chosen after the result was known, so it is exploratory; its docstring explains the split. Compare
groups with `figures/mi_gain_contrasts.csv`, which tests each pair directly. `mi_confirm.py` tests the
two contrasts found there (ST/T changes, conduction disturbance) again on fold 9, as written down in
the plan before it ran. Fold 9 was used to tune the models, so a confirmation there supports the
findings without being fully independent. The two `mi_gain.py` runs with `--seeds`, a check made
afterwards, repeat the split on seeds 3-4 alone, which the groups were not chosen on
(figures/seeds34), and on all five seeds (figures/seeds01234). "The teacher flags it" averages the
teachers of the seeds analyzed, so those groups differ a little between the three runs.

## Naming runs

`<experiment>_<lead set or setting>_s<seed>`. Tuning runs carry their setting, for example
`E1_lr0.03_wd0.1_s0`, `E2_L2_lr0.003_wd0.001_s0`, `E3_a0.7_T2_s0`, `E4_lr0.01_wd0.01_s0` and
`E5_a0.9_T4_s0`. `evaluate.py --pick` copies each winner to the seed-0 name (`E1_s0`, `E2_L2_s0`,
`E3_s0`, `E4_s0`, `E5_s0`) and writes `picked.json` there with every candidate's score. Seeds 1 to 4
use the plain names, such as `E2_L2_s1` and `E5_s4`.

## Credits

- Data: PTB-XL v1.0.3 (Wagner et al., PhysioNet, 2022; CC BY 4.0). Cite the dataset, the
  Scientific Data paper and the standard PhysioNet citation. The data is not in this repo.
- Model: `src/models.py` is ported from the PTB-XL benchmark (Strodthoff et al., 2021,
  github.com/helme/ecg_ptbxl_benchmarking, GPL-3.0).

## License

This code is released under the GNU General Public License v3.0; see `LICENSE`. The license follows
from `src/models.py`, which is ported from GPL-3.0 code. PTB-XL keeps its own CC BY 4.0 license.
