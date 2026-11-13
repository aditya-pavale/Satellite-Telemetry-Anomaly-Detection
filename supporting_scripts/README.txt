Supporting scripts for the project report
-----------------------------------------
01_rerun_corrected_models.py  Re-runs the four corrected six-channel models (XGBoost, Markov + XGBoost, AE + Random Forest,
                              AE + XGBoost) with the same seeds as running_codes/fixed_run. The report's Section 6.7 states that
                              all 24 results matched model_results.csv to within 1e-15.
02_extra_analyses.py          Reproduces the label-projection spot checks (Table 6.2), the event-level alarm view (Table 7.10)
                              and the threshold sensitivity table (Table 7.6) from the stored predictions.
Run them from a folder that contains research_dataset_2min.csv; the report's figures were drawn from the same predictions.

03a_availability_features.py   Trailing-window data-availability features from the raw samples (channels 45 and 33).
03_stage2_and_gap_features.py Availability features, development-chosen threshold, Stage 2 and the end-to-end pipeline
                              (uses 03b_stage2_core.py). Four variants in total; see ../results/selection_log.json.
04_rerun_bilstm_six_channels.py  BiLSTM on the corrected six-channel setup.
Result files written by these scripts are copied into ../results/.

Tables produced by 03: Stage 1 variants (Table 7.7), Stage 2 on the true abnormal rows (Table 7.8), end-to-end pipeline (Table 7.9).
