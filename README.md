# Separating synthetic-data gains from extra compute: diffusion augmentation for colorectal histology classification (code and reproduction package)

This repository holds the complete code of the study and two ways to check it:

- **Reproduce the reported numbers** (CPU, under a minute after the install): `python reproduce.py` regenerates every table and figure in the paper from the study's stored model outputs and compares them byte-for-byte (below).
- **Rerun the experiments** (GPU, about 48 hours): data preparation, the class-conditional diffusion generator, the synthetic pool, the 72 classifier runs and their evaluation, step by step in [`docs/RERUN.md`](docs/RERUN.md).

## Run it

Needs Python 3.12 and internet access for the package install. No GPU and no datasets.

1. Obtain the data bundle `crc_diffusion_vit_repro_data_v1.zip` (397 MB). It contains data derived from the source datasets, so it is not public: editors and reviewers can request it from the corresponding author (see the paper's data availability statement). It is a release asset of the private repository `manish-rajpoot/crc-diffusion-vit-repro-data` (release `v1`): if you were given access and are signed in to the GitHub CLI (`gh auth login`), `reproduce.py` downloads it for you. Otherwise download it yourself with `gh release download v1 -R manish-rajpoot/crc-diffusion-vit-repro-data -p "*.zip" -D data`, or put a copy you received in `data/`. Its SHA-256 is checked against `data/bundle.json`.
2. Run:

```
python reproduce.py
```

The script creates `.venv-repro`, installs the pinned packages in `requirements-repro.txt`, checks and unpacks the data bundle, regenerates everything into `repro_output/`, and compares each output with `results/MANIFEST.sha256`. It prints a PASS/FAIL table, writes `repro_output/report.txt`, and ends with `RESULT: REPRODUCED` (exit code 0) or `RESULT: NOT REPRODUCED`. It takes under a minute after the install. Every committed file in `results/` is also checked against `results/MANIFEST.sha256`. The committed `results/` folder is never modified.

Options: `--data PATH` for a bundle stored elsewhere; `--no-venv` to use an environment you prepared yourself.

## What is checked

| Check | How |
|---|---|
| Data bundle | SHA-256 of the zip (`data/bundle.json`) and of each of its 83 files (`data/DATA_MANIFEST.sha256`); each of the 72 sealed-test prediction files also against the hash recorded in the ledger |
| Experiment ledger | `runs/ledger.jsonl` is hash-chained; `verify_chain` must pass and end at the head in `results/LEDGER_HEAD.txt` |
| Tables T1-T7 and `paper_numbers.json` | regenerated from the ledger and the prediction files (including the bootstrap confidence intervals) and compared **byte-for-byte** |
| Figures F1-F8 (PNG and PDF) | regenerated and compared byte-for-byte. On another operating system or font setup the images can differ by a few anti-aliased pixels; these are reported as INFO with the pixel difference, not as failures, because every plotted number comes from `paper_numbers.json`, which is checked byte-for-byte |
| Determinism | `tests/test_s12_numbers.py` regenerates the tables twice and requires identical bytes |

Table T8 (parameter counts) needs PyTorch to recount; it is checked against its committed hash only.

### Figures in the article

The figures in the article show the same data as F1-F8, with panel titles removed and minor layout changes for the journal format (for example the "(primary contrast)" label in F4 and the legend position in F7); the plotted values are identical to those regenerated here. Article Figure 1 is the study-design diagram and is not generated from data. The other figures correspond as follows:

| Here | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 |
|---|---|---|---|---|---|---|---|---|
| Article | Figure 2 | Figure 3 | Figure 4 | Figure 5 | Figure 6 | Figure 7 | Figure 9 | Figure 8 |

## What the data bundle contains

All files are outputs of the study, not raw dataset images:

- `runs/s11_test_predictions/*.npz` (72 files, 14 MB): class probabilities (float16) and true labels of the sealed test sets (TCGA-20K, CRCHistoPhenotypes) for each of the 72 frozen models.
- `runs/s7_pool/.../manifest.json` and `round10/*.npy` (9 files, 422 MB): synthetic tiles from the diffusion generator, used only for Figure F1.
- `runs/s6_sweep/.../grid.png`: the generator sample grid in Figure F1.

## Layout

| Path | Contents |
|---|---|
| `reproduce.py` | the one-command runner for the reported numbers |
| `src/crcdiff/` | the library: data loading with a test-set seal, models (random-initialisation guard), training, diffusion generator, sampling, synthetic pool, hash-chained ledger, checkpoints, metrics |
| `scripts/` | one script per pipeline stage (`s2_` data, `s4_`-`s7_` generator and pool, `s3_`/`s8_`-`s11_` classifiers and evaluation), plus `make_paper_numbers.py` and `make_figures.py` |
| `config/` | YAML configuration: `default.yaml`, `amendment1.yaml` (the study protocol), per-stage overlays, `smoke.yaml` |
| `manifests/` | hashed file lists of every data split (file names, sizes and SHA-256; no images) |
| `tests/` | pytest suite (GPU and dataset tests skip when those are absent) |
| `docs/` | `RERUN.md`, the Gate B freeze list and the sealed-test tables used as a cross-check |
| `runs/ledger.jsonl` | the experiment ledger (1,896 rows, hash-chained) |
| `results/` | the committed tables, figures (PNG) and `MANIFEST.sha256` |
| `requirements-lock.txt`, `requirements.txt`, `pyproject.toml` | the exact training environment |
| `requirements-repro.txt` | the smaller CPU environment used by `reproduce.py` |
| `PROVENANCE.md` | source commit and SHA-256 of the files used by `reproduce.py` |

## Scope

`reproduce.py` checks the analysis from stored model outputs. Retraining the generator and the 72 classifiers needs the datasets and a GPU (about 48 hours on one laptop GPU for the frozen runs: generator 10.6 h, synthetic pool 8.7 h, RQ1 classifiers 23 h, RQ2 fine-tuning 5.4 h; Table T7); `docs/RERUN.md` gives every command. Generator training is not bitwise deterministic, so retrained models give close but not identical numbers.

## Licence

Code: MIT (`LICENSE`). The licence does not cover the STARC-9 or CRCHistoPhenotypes datasets, or data derived from them (the data bundle and Figure F1); these remain under their providers' terms and are shared for research and peer-review verification only. See the scope note in `LICENSE`.

## Datasets (cite the originals)

- STARC-9: Subramanian et al., "STARC-9: A Large-scale Dataset for Multi-Class Tissue Classification for CRC Histopathology", NeurIPS 2025 Datasets and Benchmarks Track (arXiv 2511.00383); Hugging Face `Path2AI/STARC-9`.
- CRCHistoPhenotypes: Sirinukunwattana et al., "Locality Sensitive Deep Learning for Detection and Classification of Nuclei in Routine Colon Cancer Histology Images", IEEE Transactions on Medical Imaging 35(5), 2016, doi:10.1109/TMI.2016.2525803; University of Warwick TIA Centre.
