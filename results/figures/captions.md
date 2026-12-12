# Figure caption drafts (S12)

Generated from `results/paper_numbers.json` (ledger head `9902dcbc0fc715f78d2430cc82cbd17937da4bcd404be1e189286b541e4edbc9`) by `scripts/make_figures.py`. Colours identify arms only (Okabe-Ito, colour-blind safe); no colour or mark encodes significance. Marker shape and fill repeat the encoding so every figure reads in grayscale. No p-values anywhere. Three seeds per arm.

**F1 - Generator samples and synthetic pool** (`F1_generator_samples.pdf/.png`).
Synthetic 128 x 128 px tiles from the class-conditional DDPM (EMA weights, 100 epochs, DDIM 25 steps, guidance 3, the pool settings). (a) The S6 sweep grid for this setting (first 8 of 1,000 samples per class; ledger row `s6_sweep_s5_ddpm_128px_e100_seed0_ddim25_w3.00`). (b) The first 6 tiles per class of round 10 of the 90,000-image training pool (`s7_pool_s5_ddpm_128px_e100_seed0_ddim25_w3_seed0`; round 1 reuses the sweep's per-image seeds and is therefore identical to panel a). Rows are the requested class; label fidelity (F2) shows that many tiles are not recognised as that class. No real tiles are shown. No statistics.

**F2 - Label fidelity per class and FID** (`F2_label_fidelity_fid`).
(a) Share of the 90,000 pool tiles (10,000 per class) that the real-only classical ViT (`s3_vit_b16_128px_classical_lr0.0001_seed0`) assigns to the requested class; dashed line: overall (62.5 %). (b) FID (pytorch-fid InceptionV3 pool3, an external evaluation network) between the pool and real tiles: 90,000 synthetic vs 18,000 real training or Stanford-small tiles; hatched bars use an 18,000-tile synthetic subsample (equal n); grey: real-vs-real reference at 18,000 per side. Point values, no intervals (single generator, single pool).

**F3 - RQ1 macro-F1 by arm** (`F3_rq1_macro_f1_by_arm`).
Final-step checkpoints. Filled markers and bars: sealed TCGA-20K test (n = 20,000 tiles per model), mean of 3 seeds with 95 % percentile bootstrap interval of the seed-averaged macro-F1 (2,000 tile-level resamples; **tile-level, optimistic** because TCGA-20K has no patient IDs and patient clustering is ignored). Open markers: Stanford-small validation (n = 18,000 tiles), mean of 3 seeds. Small markers: individual seeds. Each shaded group places an arm beside its matching control: real64 (64 real tiles per step, compute-matched) beside added data (32 real + 32 synthetic per step); each mixing arm lambda beside its equal-real-exposure control (fewer optimizer steps, decision 52 confound). Controls are not a trend line.

**F4 - RQ1 paired differences on TCGA-20K** (`F4_rq1_paired_differences`).
Paired seed-wise differences in macro-F1 (points; same seed index, same test tiles). Small markers: the three seeds; large marker: mean; bar: 95 % percentile interval from 2,000 **tile-level** bootstrap resamples with the same indices for both arms (optimistic, no patient IDs; seed spread not included). Dotted line: the pre-registered 1.0-point margin of decision 65a, which applies to the primary contrast (added data - real64) together with "all three seeds positive". n = 20,000 tiles.

**F5 - RQ2 CRC test macro-F1 by label fraction** (`F5_rq2_crc_by_fraction`).
CRC test split (n = 4,778 nuclei from 20 source images; patient identity unknown), final-step checkpoints at the learning rates selected on validation. Mean of 3 seeds (large), seeds (small), 95 % percentile interval from 2,000 **source-image cluster** bootstrap resamples (20 clusters). Scratch: random init; B: STARC-9 real-only pretraining; C: STARC-9 real + synthetic (lambda 0.5) pretraining. A (open marker, dashed interval): ImageNet-pretrained ViT, an **external reference only**, not part of the from-scratch protocol.

**F6 - Per-class F1 differences on TCGA-20K (post hoc)** (`F6_per_class_f1_differences`).
Per-class F1 computed from the stored confusion matrices (n = 20,000 tiles per model). Large marker: mean of the three paired seed differences (points); line and small markers: the per-seed values. No bootstrap interval. **Post hoc analysis** (decision 74): an observation with a hypothesis (colour/background diversity), not a pre-registered result.

**F7 - Robustness to perturbations (exploratory)** (`F7_robustness_exploratory`).
Drop in macro-F1 (points) from clean to perturbed Stanford-small **validation** tiles (n = 18,000 per model), mean over 3 seeds, with a 95 % **tile-level** bootstrap interval of the seed-averaged drop (2,000 resamples, same indices for all arms); the interval excludes seed spread (see `t6_robustness_exploratory.csv`, seed SD up to about 2 points). Blur sigma = 2 is plotted on a separate scale (right). **Exploratory, validation data only, not used for claims of benefit** (decisions 67, 75); differences under about 1 point are not interpretable.

**F8 - Confusion matrices on TCGA-20K** (`F8_confusion_tcga20k`).
Confusion matrices of the classical baseline (a) and the added-data arm (b), summed over the 3 seeds (n = 60,000 predictions = 3 x 20,000 tiles), row-normalised to the percentage of each true class; cells below 0.5 % are left blank. Descriptive; no intervals.
