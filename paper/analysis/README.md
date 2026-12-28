# Manuscript analyses

Every number in the paper is computed by these scripts from the per-item test
predictions that training stores under `data/runs/` (written by the notebook below).
The paper's own predictions for LIDC-IDRI and Chákṣu are in `paper/predictions/`:
unzip `runs_lidc.zip` and `runs_chaksu.zip` into `data/` (each holds a `runs/` folder).
The LNDb predictions are not included, because LNDb's licence (CC BY-NC-ND 4.0) does
not allow redistributing material derived from it; the LNDb steps need LNDb itself
and a run of the notebook's external-test cell. The scripts also read the processed
report-level cohorts (`data/processed/*_report`), built as in the top-level README. The scripts run on CPU and do not train or
rescore a network. Run them from this folder, or from anywhere: each script finds
the repository root from its own location.

The training runs are produced by `backend/notebooks/train_evaluate.ipynb`
(config `configs/notebooks/study.yaml`, panel weight 0.3, seeds 42/43/44,
folds `configs/folds/folds_{lidc,chaksu}.json`, split seed 42).

## Inputs

| Path under `data/runs/` | Contents |
|---|---|
| `lidc_report_seed{42,43,44}` | LIDC-IDRI, all arms, one folder per seed, plus `external_lndb/` |
| `chaksu_report_seed42` | Chákṣu, seed 42 |
| `chaksu_report_seeds43_44` | Chákṣu, seeds 43 and 44 |
| `lidc_report_weight03`, `chaksu_report_weight03` | DUP, Field-soft and Disp-only at weight 0.3 (read first; they take priority) |

The reference-diagnosis analysis also reads
`data/raw/lidc-idri/others/tcia-diagnosis-data-2012-04-20.xls` (TCIA), and needs `xlrd`.

## Running

```
python run_all.py              # all steps, in order (about 12 h on a laptop CPU)
python run_all.py reanalysis   # one step
```

`compute` takes about 2 h (about 20 min per cohort and seed) and `bootstrap` about
45 min per cohort, and `dispersion` about 2 h per cohort; every other step takes minutes. `ms_compute.py` saves after each
cohort and seed, so an interrupted run resumes where it stopped, and
`python ms_compute.py LIDC 43` runs a single pair.

Each script writes a `.pkl` next to itself, and a `log_*.txt` with its printed output.

| Step | Script(s) | Manuscript |
|---|---|---|
| compute | `ms_compute.py` | triage rows of unchanged arms, reused by `ms_w03.py` |
| main | `ms_w03.py <cohort> <seed>` | main tables: per-field ρ, the secondary metrics of Supplementary Table S10 (`s1`–`s4` in the code), AUC, triage |
| bootstrap | `boot_triage.py <cohort> 2000 10` | triage and AUC intervals (about 45 min per cohort) |
| lndb | `lndb_w03.py` | external LNDb table |
| subsets | `ms_subsets.py`, `ms_subsets_w.py` | panel size, camera, median-3, rounded VCDR (Robustness) |
| baselines | `rev_handcrafted.py`, `rev_fields_w.py`, `rev_sigma_w.py`, `rev_embed.py` | hand-crafted ridge, related fields, training-only scales, frozen ResNet-50 / DINOv2 embeddings, and `rev_embed.py raw` for the raw-dispersion target (about 40 min each; needs the torchvision ResNet-50 and DINOv2 hub weights) |
| reanalysis | `reanalysis.py <cohort> A/B/C` | field prioritisation table, matched-budget figure, deployment-style table |
| workload | `review_workload.py` | field prioritisation as highly disputed fields per 100 field reviews |
| second | `second_reading.py <cohort>` | second-reading replay and pair-to-pair agreement (Supplementary Section S4; reads the recorded ratings, so needs pylidc and the Chákṣu release CSVs) |
| first | `first_reading.py <cohort>` | the first-reading rule (a table of the first rating, no image) against the image signals, and rules that join the two; the protocol, including the claim that failed, is in the file (Section 4.3, Supplementary Section S4; about 1 min on LIDC-IDRI, 4 min on Chákṣu; same inputs as `second`) |
| firstlndb | `first_reading_lndb.py` | the same rules on LNDb with the LIDC-IDRI tables applied unchanged (about 90 s; needs the LNDb outputs) |
| glaucoma | `glaucoma_votes.py` | predicted VCDR disagreement and split glaucoma decisions (Chákṣu) |
| routing | `field_routing.py <cohort>`, `undecided_routing.py` | combining the fields for routing, event counts and the margin, seed ensemble; routing of the undecided nodules |
| external | `lndb_prio.py` | field prioritisation on LNDb |
| reference | `anchor.py` | disagreement and the reference diagnosis |
| audits | `bin_audit.py`, `clamp_audit.py` | annotation-dependent preprocessing (Robustness) |
| level | `level_aware.py` | level-aware evaluation: level-only references, level-adjusted rho (on Chákṣu against the camera-normalised mean recorded value; needs the raw Chákṣu tables under `chaksu_raw`), independent readers, all 1377 nodules, LNDb (about 30 min; needs the DINOv2 embeddings cached by `rev_embed.py`) |
| perfield | `perfield_ci.py` | Field-disp minus Field-soft and DUP on every field, with patient-clustered intervals (about 10 min) |
| levelx | `level_extra.py` | level-aware contrasts needing no network: the frozen DINOv2 and hand-crafted ridge baselines raw and level-adjusted, Field-disp minus every arm and baseline, and the adjustment for all fields' levels (about 30 min) |
| netlevel | `network_level.py` | the network-predicted level (Supplementary Section S5, reference iv; Table S13): the level read from the rating histograms of the saved seed-42 LIDC-IDRI networks, mapped to expected disagreement, against Field-disp at the same seed. Reads `paper/predictions/lidc_network_levels_s42.npz`, which `network_level_infer.py` rebuilds from the weights (weights not released) |
| split | `level_split.py`, `level_zero.py` | the exact level split of Spearman's rho (Section 3.6, Eq. 5; Supplementary Table S12) with its ceilings, permutation test and intervals, all 1377 LIDC-IDRI nodules, the absolute SD of the Chákṣu size fields; each arm's level-adjusted rho with its interval against zero. Scoring of stored predictions only, nothing is trained (under 3 min each; `LS_BIN=4` or `16` repeats the Chákṣu split with other stratum sizes) |
| heldout | `level_heldout.py` | the level split with the level read from held-out readers, the pair-to-pair reliability of the panels with the approximate highest expected rho, and 500 simulated LIDC-IDRI panels that differ by chance alone (Section 4.2, Supplementary S3; under 2 min each). No network is trained |
| robust | `level_robust.py` | LIDC-IDRI: planted disputes, which show that the pair-to-pair test has no power there (Supplementary S3; about 3 min per setting). Chákṣu: a first version of the habit removal, superseded by `level_sources.py` (needs the feature cache of `rev_handcrafted.py`). No network is trained |
| sources | `level_sources.py` | the exact split into level, expert habits and remainder on Chákṣu, the pair-to-pair agreement with habits removed, and the check of the split on planted signals, on Chákṣu and LIDC-IDRI (Section 4.2, Fig. 3; Supplementary S3; under 5 min each; needs the raw Chákṣu annotations). No network is trained |
| bound | `level_bound.py`, `perfield_intervals.py` | the largest rho and AUC that any function of the rating level can reach, the level split of the AUC for highly disputed pairs (Section 4.2; Supplementary S3), and the per-field intervals of Fig. 2; uses `field_disagreement.metrics.source_split`, the released function for other datasets (about 1 min each). Nothing is trained or fitted |
| embedfair | `rev_embed_fair.py <cohort>` | the DINOv2 ridge refitted on the training items only, as the networks are, and its average with Field-disp against the average of two Field-disp seeds (Section 4.5; Supplementary S3; about 3 min per cohort; needs the embeddings cached by `rev_embed.py`) |
| meancorr, meancorrlndb | `mean_corrected.py <cohort>` | the stored predictions scored against the relative SD of Mestdagh et al. (2018), the SD divided by the largest one possible at the observed mean, with its level-only bound and level split (Section 4.2; Supplementary S3; under a minute; LNDb needs its outputs) |
| dispersion | `rev_dispersion.py <cohort>` | every arm re-scored against seven other dispersion measures (Supplementary Table S5; about 2 h per cohort) |
| stability | `boot_triage.py <cohort> 500 50 0,1,2,3,4 halv50`, `halving_check.py` | triage intervals with 50 halvings per draw (about 50 min per cohort) |
| print | `ms_print_w03.py`, `extra_w03.py`, `drop_bkl.py`, `rean_print.py` | print the numbers as quoted in the text |

The figures are drawn by `../figures/make_figures.py` from the printed values, and the
illustrative cases by `../figures/fig_cases.py` from the stored predictions (case chosen by
a fixed rule, stated in the script).

## Conventions

* Bootstraps resample patients within each test fold; the same draws are used for
  every arm and seed, so contrasts are paired. Seeds are pooled draw by draw.
* Random generators are seeded inside each script, so a rerun reproduces every digit.
* `ROOT` (the repository root) is derived from each script's location; scripts can
  be run from any working directory.

The secondary metrics of Supplementary Table S10 (report-level ρ, partial ρ, contested AUC, contested leakage) are named `s1` to `s4` in the code and result files.
