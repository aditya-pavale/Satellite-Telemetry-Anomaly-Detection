# modelling/

- `cells/` the cell sources of the five models, exactly as run in the corrected six-channel run (`c_setup.py` and `c_help.py` define data, folds, features and metrics; `c_m1.py` to `c_m5.py` are the models).
- `scripts/` numbered runners; see `scripts/README.txt`. Run them from this folder: `python scripts/01_rerun_corrected_models.py`.
- `notebooks/` the original notebooks with stored outputs (integrity and leakage checks; all five models for the Phase 2 final presentation).
- `data/` the compressed one-minute and two-minute research datasets. Unzip into this folder before running.
- `FIXES.md` the six problems found in the first evaluation, what was done about each and what remains.
- `experiments/` the small experiments behind the decisions recorded in `FIXES.md` (BiLSTM and XGBoost settings).
- `notebooks/03_...` and `04_...` executed notebooks of the earlier nine-channel run and of the corrected six-channel run, with their stored outputs.
- `../results/earlier_nine_channel_run_model_results.csv` the results of the earlier nine-channel run (the source of the BiLSTM PR-AUC 0.654 quoted in the report).
