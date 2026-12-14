# Rerunning the experiments

This guide reruns the study from the raw datasets: data preparation, the class-conditional diffusion generator, the
synthetic pool, the 72 classifier runs and the sealed-test evaluation. For regenerating the tables and figures from
the stored model outputs (CPU, under a minute) use `reproduce.py` instead (see the README).

## Before you start

- **Hardware.** One NVIDIA GPU with 8 GB of memory is enough; the study used an RTX 5060 Laptop GPU (8 GB) on
  Windows 11. Wall-clock times below are from that machine and come from the experiment ledger
  (`results/tables/t7_compute_budget.csv`): generator 10.6 h, synthetic pool 8.7 h, RQ1 classifiers 23 h in total,
  RQ2 fine-tuning 5.4 h in total. All models are trained from random initialisation, except the ImageNet ViT that
  is reported as an external reference only.
- **Environment.** CPython 3.12 and the exact package versions in `requirements-lock.txt` (PyTorch 2.11.0, CUDA 12.8
  build). With [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements-lock.txt --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

  On Linux or macOS use `.venv/bin/python`. Then check the install: `.venv/Scripts/python.exe -m pytest -q`
  (GPU and dataset tests skip when those are not present).
- **Datasets** (not redistributed; see `config/default.yaml` for sources):
  STARC-9 is downloaded by stage A from Hugging Face `Path2AI/STARC-9` at the pinned revision
  `06e80900204d099b2f0409772f94baf1687f754f` (set `HF_TOKEN` if your account needs one).
  CRCHistoPhenotypes must be obtained from its providers (Sirinukunwattana et al., IEEE TMI 2016) and placed under
  `Datasets/` as set in `config/default.yaml`. Stage A writes hashed manifests of the prepared splits (file
  names, sizes, SHA-256); compare them with the study's manifests in `manifests/` (same file names and `.sha256`
  values when the data match) before training.
- **Smoke run first.** `config/smoke.yaml` (64 px, a few tiles per class, one epoch) exerc- **Fresh ledger.** All scripts record to `runs/ledger.jsonl`, which in this repository is the study's own
  ledger (used by `reproduce.py`), and it records that every sealed test set has already been read once. Rerun
  in a separate clone and, in that clone, move the study's ledger and freeze list aside before stage B:
  `runs/ledger.jsonl` to `runs/study_ledger.jsonl` and `docs/gateB_checkpoints.csv` to
  `docs/study_gateB_checkpoints.csv`. The scripts then start a new hash-chained ledger, and
  `scripts/s11_freeze.py` builds the freeze list of your own checkpoints before the sealed-test step.
dger.jsonl`) so that your own runs, checkpoints and test reads are recorded and
  checked separately.
- **Determinism.** Classifier runs are seeded; generator training is not bitwise deterministic, so a rerun gives a
  different generator and pool, and close but not identical downstream numbers.

All commands are run from the repository root with the environment's Python.

## Stage A - data (needs the datasets and network access; no GPU)

| Step | Command | Check |
|---|---|---|
| STARC-9 tiles (train 18,000; Stanford-small val 18,000; TCGA-20K test 20,000), 128 px cache | `python scripts/s2_acquire.py -c config/amendment1.yaml --roles train,val,test` | `manifests/starc9_train-val-test_128px_f47d9c33cde2baba.csv` and its `.sha256` |
| CRCHistoPhenotypes split by source image, label fractions | `python scripts/s2_make_crc_splits.py -c config/amendment1.yaml` | `manifests/crc_histo_split_Biomedical_complete_4d3cad542794ae6b.csv` (+ `.sha256`), `manifests/crc_histo_label_fractions_..._4d3cad542794ae6b.json` |

Dataset files are never committed (`Datasets/` is git-ignored); sources and licences: `config/default.yaml`.


## Stage B - generator and synthetic pool (GPU)

| Step | Command | Ledger ids | Time (this machine) |
|---|---|---|---|
| Train the conditional DDPM in 10 resumable segments of 10 epochs, evaluate each | `python scripts/s5_run_generator.py -c config/amendment1.yaml -o generator.deterministic=false` | `s5_ddpm_128px_e100_seed0`, `s5_eval_s5_ddpm_128px_e100_seed0_e010..e100` | 639 min |
| Sampler/guidance sweep | `python scripts/s6_sweep.py -c config/amendment1.yaml -o generator.deterministic=false` | `s6_sweep_s5_ddpm_128px_e100_seed0_ddim{25,50}_w{1.00,1.50,2.00,3.00}` | 3-51 min per setting |
| 90,000-image pool (10 rounds) and its evaluation | `python scripts/s7_make_pool.py -c config/amendment1.yaml -o generator.deterministic=false` | `s7_pool_s5_ddpm_128px_e100_seed0_ddim25_w3_seed0` (+ `_round01..10`, `_eval_rounds01-10`) | 520 min |

Generator training is not bitwise deterministic; a re-run gives a different generator and pool.


## Stage C - classifiers (GPU, validation only)

Queue drivers that ran these jobs, in order: `scripts/s3_baseline_sweep.py`, `scripts/s8_run_arms.py`, `scripts/s9_run_queue.py`, `scripts/s10_run_queue.py`, `scripts/s11_run_queue.py` (each resumable; see its docstring). The table lists the single-run command for each of the 72 checkpoints in the Gate B freeze list `docs/gateB_checkpoints.csv` (final-step checkpoints; the learning rates of the RQ2 runs are the ones selected on validation). The RQ2 arms B and C initialise from the classical and lambda 0.5 STARC-9 final checkpoints of the same seed (ledger field `init_details.init_experiment_id`; see `scripts/s9_finetune.py`); A downloads the public timm ImageNet weights (external reference only). Minutes are the ledger median of the arm with min and max (`results/tables/t7_compute_budget.csv`).

|#|experiment id|role|training command (validation only)|min/run: median of arm (min-max) [1]|
|---|---|---|---|---|
|1|`s8_vit_b16_128px_none_seed0`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm none --seed 0`|40 (39-40)|
|2|`s8_vit_b16_128px_none_seed1`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm none --seed 1`|40 (39-40)|
|3|`s8_vit_b16_128px_none_seed2`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm none --seed 2`|40 (39-40)|
|4|`s3_vit_b16_128px_classical_lr0.0001_seed0`|TCGA-20K|`python scripts/s3_train_classifier.py -c config/amendment1.yaml -c config/baselines_s3.yaml --arm classical --lr 0.0001 --seed 0`|43 (41-44)|
|5|`s8_vit_b16_128px_classical_seed1`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm classical --seed 1`|43 (41-44)|
|6|`s8_vit_b16_128px_classical_seed2`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm classical --seed 2`|43 (41-44)|
|7|`s8_vit_b16_128px_lam0.5_seed0`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam0.5 --seed 0`|44 (43-45)|
|8|`s8_vit_b16_128px_lam0.5_seed1`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam0.5 --seed 1`|44 (43-45)|
|9|`s8_vit_b16_128px_lam0.5_seed2`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam0.5 --seed 2`|44 (43-45)|
|10|`s8_vit_b16_128px_lam1_seed0`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam1 --seed 0`|44 (43-44)|
|11|`s8_vit_b16_128px_lam1_seed1`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam1 --seed 1`|44 (43-44)|
|12|`s8_vit_b16_128px_lam1_seed2`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam1 --seed 2`|44 (43-44)|
|13|`s8_vit_b16_128px_lam3_seed0`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam3 --seed 0`|44 (44-44)|
|14|`s8_vit_b16_128px_lam3_seed1`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam3 --seed 1`|44 (44-44)|
|15|`s8_vit_b16_128px_lam3_seed2`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam3 --seed 2`|44 (44-44)|
|16|`s8_vit_b16_128px_lam5_seed0`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam5 --seed 0`|45 (44-45)|
|17|`s8_vit_b16_128px_lam5_seed1`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam5 --seed 1`|45 (44-45)|
|18|`s8_vit_b16_128px_lam5_seed2`|TCGA-20K|`python scripts/s8_train_arm.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml --arm lam5 --seed 2`|45 (44-45)|
|19|`s9_vit_b16_128px_classical_realexp480k_seed0`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 15000 --seed 0`|29 (29-29)|
|20|`s9_vit_b16_128px_classical_realexp480k_seed1`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 15000 --seed 1`|29 (29-29)|
|21|`s9_vit_b16_128px_classical_realexp480k_seed2`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 15000 --seed 2`|29 (29-29)|
|22|`s9_vit_b16_128px_classical_realexp360k_seed0`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 11250 --seed 0`|21 (21-23)|
|23|`s9_vit_b16_128px_classical_realexp360k_seed1`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 11250 --seed 1`|21 (21-23)|
|24|`s9_vit_b16_128px_classical_realexp360k_seed2`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 11250 --seed 2`|21 (21-23)|
|25|`s9_vit_b16_128px_classical_realexp180k_seed0`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 5625 --seed 0`|11 (11-11)|
|26|`s9_vit_b16_128px_classical_realexp180k_seed1`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 5625 --seed 1`|11 (11-11)|
|27|`s9_vit_b16_128px_classical_realexp180k_seed2`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 5625 --seed 2`|11 (11-11)|
|28|`s9_vit_b16_128px_classical_realexp120k_seed0`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 3750 --seed 0`|7.5 (7.5-7.6)|
|29|`s9_vit_b16_128px_classical_realexp120k_seed1`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 3750 --seed 1`|7.5 (7.5-7.6)|
|30|`s9_vit_b16_128px_classical_realexp120k_seed2`|TCGA-20K|`python scripts/s9_train_control.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --steps 3750 --seed 2`|7.5 (7.5-7.6)|
|31|`s10_vit_b16_128px_adddata_lam1_seed0`|TCGA-20K|`python scripts/s10_train_adddata.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s10.yaml --seed 0`|65 (65-65)|
|32|`s10_vit_b16_128px_adddata_lam1_seed1`|TCGA-20K|`python scripts/s10_train_adddata.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s10.yaml --seed 1`|65 (65-65)|
|33|`s10_vit_b16_128px_adddata_lam1_seed2`|TCGA-20K|`python scripts/s10_train_adddata.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s10.yaml --seed 2`|65 (65-65)|
|34|`s11_vit_b16_128px_real64_seed0`|TCGA-20K|`python scripts/s11_train_real64.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s11.yaml --seed 0`|65 (65-68)|
|35|`s11_vit_b16_128px_real64_seed1`|TCGA-20K|`python scripts/s11_train_real64.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s11.yaml --seed 1`|65 (65-68)|
|36|`s11_vit_b16_128px_real64_seed2`|TCGA-20K|`python scripts/s11_train_real64.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s11.yaml --seed 2`|65 (65-68)|
|37|`s9_rq2_scratch_f0.1_lr3e-05_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 0.1 --lr 3e-05 --seed 0`|2.1 (2.1-2.1)|
|38|`s9_rq2_scratch_f0.1_lr3e-05_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 0.1 --lr 3e-05 --seed 1`|2.1 (2.1-2.1)|
|39|`s9_rq2_scratch_f0.1_lr3e-05_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 0.1 --lr 3e-05 --seed 2`|2.1 (2.1-2.1)|
|40|`s9_rq2_scratch_f0.2_lr3e-05_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 0.2 --lr 3e-05 --seed 0`|2.1 (2.0-2.1)|
|41|`s9_rq2_scratch_f0.2_lr3e-05_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 0.2 --lr 3e-05 --seed 1`|2.1 (2.0-2.1)|
|42|`s9_rq2_scratch_f0.2_lr3e-05_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 0.2 --lr 3e-05 --seed 2`|2.1 (2.0-2.1)|
|43|`s9_rq2_scratch_f1_lr3e-05_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 1 --lr 3e-05 --seed 0`|7.4 (7.2-7.5)|
|44|`s9_rq2_scratch_f1_lr3e-05_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 1 --lr 3e-05 --seed 1`|7.4 (7.2-7.5)|
|45|`s9_rq2_scratch_f1_lr3e-05_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm scratch --fraction 1 --lr 3e-05 --seed 2`|7.4 (7.2-7.5)|
|46|`s9_rq2_starc9_real_f0.1_lr0.0001_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 0.1 --lr 0.0001 --seed 0`|2.1 (2.1-2.2)|
|47|`s9_rq2_starc9_real_f0.1_lr0.0001_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 0.1 --lr 0.0001 --seed 1`|2.1 (2.1-2.2)|
|48|`s9_rq2_starc9_real_f0.1_lr0.0001_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 0.1 --lr 0.0001 --seed 2`|2.1 (2.1-2.2)|
|49|`s9_rq2_starc9_real_f0.2_lr0.0001_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 0.2 --lr 0.0001 --seed 0`|2.2 (2.1-2.2)|
|50|`s9_rq2_starc9_real_f0.2_lr0.0001_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 0.2 --lr 0.0001 --seed 1`|2.2 (2.1-2.2)|
|51|`s9_rq2_starc9_real_f0.2_lr0.0001_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 0.2 --lr 0.0001 --seed 2`|2.2 (2.1-2.2)|
|52|`s9_rq2_starc9_real_f1_lr3e-05_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 1 --lr 3e-05 --seed 0`|9.1 (7.2-9.2)|
|53|`s9_rq2_starc9_real_f1_lr3e-05_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 1 --lr 3e-05 --seed 1`|9.1 (7.2-9.2)|
|54|`s9_rq2_starc9_real_f1_lr3e-05_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real --fraction 1 --lr 3e-05 --seed 2`|9.1 (7.2-9.2)|
|55|`s9_rq2_starc9_real_synth_lam0.5_f0.1_lr3e-05_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 0.1 --lr 3e-05 --seed 0`|2.2 (2.1-2.2)|
|56|`s9_rq2_starc9_real_synth_lam0.5_f0.1_lr3e-05_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 0.1 --lr 3e-05 --seed 1`|2.2 (2.1-2.2)|
|57|`s9_rq2_starc9_real_synth_lam0.5_f0.1_lr3e-05_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 0.1 --lr 3e-05 --seed 2`|2.2 (2.1-2.2)|
|58|`s9_rq2_starc9_real_synth_lam0.5_f0.2_lr0.0001_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 0.2 --lr 0.0001 --seed 0`|2.2 (2.1-2.3)|
|59|`s9_rq2_starc9_real_synth_lam0.5_f0.2_lr0.0001_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 0.2 --lr 0.0001 --seed 1`|2.2 (2.1-2.3)|
|60|`s9_rq2_starc9_real_synth_lam0.5_f0.2_lr0.0001_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 0.2 --lr 0.0001 --seed 2`|2.2 (2.1-2.3)|
|61|`s9_rq2_starc9_real_synth_lam0.5_f1_lr0.0001_seed0`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 1 --lr 0.0001 --seed 0`|7.2 (7.2-194)|
|62|`s9_rq2_starc9_real_synth_lam0.5_f1_lr0.0001_seed1`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 1 --lr 0.0001 --seed 1`|7.2 (7.2-194)|
|63|`s9_rq2_starc9_real_synth_lam0.5_f1_lr0.0001_seed2`|CRC test|`python scripts/s9_finetune.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --arm starc9_real_synth_lam0.5 --fraction 1 --lr 0.0001 --seed 2`|7.2 (7.2-194)|
|64|`s9_rq2_imagenet_reference_f0.1_lr0.0001_seed0`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 0.1 --lr 0.0001 --seed 0`|1.9 (1.9-1.9)|
|65|`s9_rq2_imagenet_reference_f0.1_lr0.0001_seed1`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 0.1 --lr 0.0001 --seed 1`|1.9 (1.9-1.9)|
|66|`s9_rq2_imagenet_reference_f0.1_lr0.0001_seed2`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 0.1 --lr 0.0001 --seed 2`|1.9 (1.9-1.9)|
|67|`s9_rq2_imagenet_reference_f0.2_lr3e-05_seed0`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 0.2 --lr 3e-05 --seed 0`|1.9 (1.9-1.9)|
|68|`s9_rq2_imagenet_reference_f0.2_lr3e-05_seed1`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 0.2 --lr 3e-05 --seed 1`|1.9 (1.9-1.9)|
|69|`s9_rq2_imagenet_reference_f0.2_lr3e-05_seed2`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 0.2 --lr 3e-05 --seed 2`|1.9 (1.9-1.9)|
|70|`s9_rq2_imagenet_reference_f1_lr0.0001_seed0`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 1 --lr 0.0001 --seed 0`|6.5 (6.5-6.5)|
|71|`s9_rq2_imagenet_reference_f1_lr0.0001_seed1`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 1 --lr 0.0001 --seed 1`|6.5 (6.5-6.5)|
|72|`s9_rq2_imagenet_reference_f1_lr0.0001_seed2`|CRC test|`python scripts/s9_imagenet_reference.py -c config/amendment1.yaml -c config/baselines_s3.yaml -c config/s8_arms.yaml -c config/s9.yaml --fraction 1 --lr 0.0001 --seed 2`|6.5 (6.5-6.5)|

[1] Wall-clock minutes from the ledger (`duration_s`) include laptop sleep, so the median per arm is reported, not the mean. The 194-min maximum for RQ2 C at 100 % is seed 1 (`s9_rq2_starc9_real_synth_lam0.5_f1_lr0.0001_seed1`): one continuous job (ledger `resumes` 0), with a ~188-min stall between steps 1,678 and 2,517; its metrics are normal.


## Stage D - Gate B, statistics, exploratory (closed)

| Step | Command | Note |
|---|---|---|
| Freeze list | `python scripts/s11_freeze.py` | verifies every checkpoint SHA-256 against the ledger |
| Sealed tests | `python scripts/s11_test_eval.py --final` | **already executed in the study; the shipped ledger refuses repeats.** Writes `runs/s11_test_predictions/*.npz` (float16 probabilities, hashes in the ledger) |
| Bootstrap statistics | `python scripts/s11_test_stats.py` | CPU; writes `docs/s11_test_*.csv`. Needs the 72 prediction `.npz` files, which are **not in Git** |
| Exploratory robustness / attention | `python scripts/s11_exploratory.py` | GPU, validation tiles only |


## Stage E - tables and figures

```
python scripts/make_paper_numbers.py
python scripts/make_figures.py
python -m pytest -q tests/test_s12_numbers.py
```

These read the ledger and the stored sealed-test predictions (`runs/s11_test_predictions/*.npz`). For the study's
own outputs, `reproduce.py` fetches and checks these files and runs the same scripts.
