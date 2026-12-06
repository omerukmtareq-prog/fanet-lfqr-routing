# Additional runs r2026.12.04

Added runs only; every earlier job and config is unchanged. Job matrix: `python runpod/make_jobs.py r2 OUT --selected campaign/r2026.09.21-pilot03/tuning/selected_final` (207 jobs, `jobs_r2.txt`).

* heuristic+ (`heur_plus`) in the 19 sensitivity conditions (5 reps) and the 4 scaling sizes (3 reps)
* QMR and QMR+ with the required-velocity filter disabled (`qmr_novf`, `qmr_plus_novf`; `qmr_velocity_filter=False`), final split, 10 reps
* LFQR ablation without the residual-energy feature (`abl_no_energy_feature`, `feature_mask=no_energy`), 5 reps

Code sha256 `e95b9d9e6f8bd3a12f8a6a0a1379cd79eb4a64e058ed3ee6f7750de5ce6378a9` (adds only the `qmr_velocity_filter` switch, default True; re-run earlier jobs reproduce their records). 26/26 tests passed on the pod. Run on one 32-vCPU RunPod CPU pod on 2026-12-04 (about 22 min).

`r2_replicates.csv` is the replicate-level aggregation (`runpod/aggregate.py`) and `r2_training.csv` the training curves. `analysis/` holds the scripts that produce Tables 4-9 and Figs. 2, 5, 6 and 7 of the paper from `../r2026.09.21-pilot03/combined_replicates.csv` and `r2_replicates.csv`, and check every number quoted in its text: run `python analysis/make_figs_tables.py` and then `python analysis/verify_claims.py` from this folder (outputs go to `analysis/out/`).
