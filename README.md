# AttentiveFP model of the Tox21 endpoints

Code, partitions, hyper-parameter search results, stored predictions and tables for the AttentiveFP / Tox21 analysis of a *Rosa damascena* phytochemical study.
The model is a graph attention network (AttentiveFP) trained on the 12 Tox21 assays of MoleculeNet. Three partitioning designs (scaffold-balanced, random, similarity-cluster) were run with seven seeds each (2026-2032); hyper-parameters were chosen among 31 configurations on two separate search splits (seeds 1000 and 1001).

## What is in this repository

| Folder | Content |
|---|---|
| `scripts/` | numbered analysis steps `00`-`10`, `13`, `15`, `17`, `18` and `common.py` (model, featurization, seeds) |
| `data/` | cleaned compound table, exclusions, label counts, scaffold/cluster assignments, the study compounds, copy of the MoleculeNet `tox21.csv.gz` |
| `splits/` | train/validation/test indices of every run |
| `hpo/` | the 31 evaluated configurations, their scores, the selected configuration |
| `runs/` | per run: `prob_all.npy` (predicted scores for all compounds), `ad.npz`, `study.npz`, `history.csv`, `metrics.json` |
| `outputs/` | all result tables (`performance_*`, `ad_*`, `calibration_*`, `bootstrap_*`, `study_predictions_*`, ...), `verification_report.json`, environment files |
| `figures/` | figures as PNG and PDF |
| `logs/` | logs of the main steps |

## What is NOT in this repository (archived separately)

Large regenerable or binary files are kept out of Git: trained weights (`runs/*/model.pt`), graph embeddings (`runs/*/emb_all.npy`), the compound graphs (`data/graphs.pkl`), the fingerprint matrix and the pairwise similarity matrix (`data/morgan_counts_r2_2048.npy`, `data/sim_count_morgan2.npy`, about 0.24 GB).
They are in the archive deposited with this repository https://doi.org/10.5281/zenodo.25730347. Steps `01` and `02` regenerate the graphs, fingerprints and similarity matrix from `data/tox21_raw_moleculenet.csv.gz`.
Steps `06` (applicability domain) and `09` (independent verification) read `emb_all.npy` and the similarity matrix; to run them without retraining, copy the archived files into `runs/` and `data/`.

Not included: fingerprint baselines (random forest, logistic regression, MLP), whose runs were not completed. The conformal-prediction outputs (`outputs/conformal_*`, `figures/fig_conformal_coverage.*`) are included although they are not used in the manuscript.

## Environment

Python 3.10; PyTorch 2.3.0 (CUDA 12.1); DeepChem 2.8.0; DGL 2.2.1 and DGL-LifeSci 0.3.2 (used only to check the PyTorch AttentiveFP implementation in `common.py` against the reference `AttentiveFPPredictor`, step `00`); RDKit 2026.03.5; scikit-learn 1.7.2; NumPy 1.26.4; pandas 2.3.3; SciPy 1.15.3.
`environment.yml` lists these; the complete `pip freeze` is in `outputs/environment_pip_freeze.txt`. Training used one NVIDIA GTX 1650 (4 GB), about 9 min per run. CPU works but is slower.
Final runs use deterministic CUDA algorithms (`TOX21_DETERMINISTIC=1`, default); a repeated run with the same seed gave bit-identical predictions (`outputs/reproducibility_rerun.csv`). The hyper-parameter search used `TOX21_DETERMINISTIC=0`.

## Run order (from the repository root)

```
python scripts/00_verify_port.py                 # PyTorch AttentiveFP vs dgllife AttentiveFPPredictor (double precision)
python scripts/01_prepare_data.py                # standardization, merging, featurization
python scripts/02_make_splits.py                 # random / scaffold-balanced / cluster splits, similarity summary
python scripts/03_hpo.py --worker K --nworkers 3 # K = 0,1,2 (parallel workers)
python scripts/03_hpo.py --summarize             # writes hpo/selected_config.json
python scripts/04_train_final.py                 # 3 designs x 7 seeds
python scripts/04_train_final.py --designs scaffold --cfg hpo/legacy_config.json --tag legacycfg_   # previous configuration (sensitivity)
python scripts/04_train_final.py --designs scaffold --seeds 2026 --tag rerun_                        # determinism check
python scripts/05_aggregate.py                   # performance tables
python scripts/06_ad.py                          # applicability domain
python scripts/07_predictions_figures.py         # study-compound predictions, figures
python scripts/08_sensitivity.py
python scripts/09_verify_outputs.py              # independent recomputation of metrics, splits, AD and tables -> outputs/verification_report.json
python scripts/10_supplementary_analyses.py      # similarity bins, AD comparisons, calibration (Brier, BSS, ECE)
python scripts/13_context_checks.py              # split difficulty, Tox21 flavonoid context
python scripts/15_uncertainty_checks.py         # bootstrap intervals, overlap of test compounds with search validation sets, conformal prediction
python scripts/17_decompose_improvement.py       # needs per-seed AUCs of the earlier pipeline, not included (set TOX21_PREVIOUS_AGGREGATE)
python scripts/18_manuscript_tables.py           # assembles the tables
```
Run directories whose names start with a tag (`legacycfg_`, `rerun_`) are sensitivity runs and are excluded from the main tables.

## Data

Input: the Tox21 data set as distributed with MoleculeNet (Wu et al., Chem. Sci. 2018, 9, 513-530), `data/tox21_raw_moleculenet.csv.gz`; checksum in `data/prep_summary.json`. Tox21 data come from the Tox21 program (NIH/EPA/FDA); please cite the original sources when reusing them.

## Citation

Archive (code, stored predictions, trained models and the large regenerable files): https://doi.org/10.5281/zenodo.25730347

[manuscript reference to be added]

## License

Code: MIT (`LICENSE`). Tables, figures and stored predictions are released under CC BY 4.0. The Tox21 data keep the terms of their original source.
