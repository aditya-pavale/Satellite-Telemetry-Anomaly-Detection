# Fixed run: what changed and what the results are

This work is a leak-aware benchmark of five models on ESA Mission 3 telemetry.

Everything here lives in `running_codes/fixed_run/`. The original notebook, results and `Phase3_final.pptx` figures are untouched.

* `esa_models_fixed_no_bilstm.ipynb` / `..._executed.ipynb`: the four re-run models (XGBoost, Markov+XGBoost, AE+RandomForest, AE+XGBoost). 0 errors.
* `esa_models_fixed.ipynb`: same notebook including the BiLSTM (not re-run; see below).
* `model_results.csv`, `baseline_results.csv`, `figures/`: outputs of the final run. `c_*.py` are the cell sources, `build*.py` assembles them.
* `exp_bilstm.py`, `exp_xgb.py`, `exp_xgb2.py`: the experiments behind the decisions below.

## The six problems and what was done

| # | Problem | Fix | Status |
|---|---|---|---|
| 1 | The 9 channels were chosen from events of all years. Channels 19/20/21 came from the 2007 event, which is in the holdout. | Channels are now chosen only from Anomaly events before 2007 (labels.csv: id_1, id_2, id_5 -> 43/44/45; id_8 -> 31/32/33). 6 channels; without the label-revealing 44 and 32, 4 channels. | Fixed for the holdout. The dev folds still see later events, so dev-fold scores are not fully independent. |
| 2 | BiLSTM training loss almost flat | Tested no noise/dropout/batch-norm and a bigger network on dev fold 2: loss 0.98 -> 0.93 and PR-AUC about 0.11 in every case. | Not a tuning bug: the 0/1 flags carry little learnable signal. BiLSTM not re-run (see below). |
| 3 | ARIMA assumes continuous data; the signals are 0/1 | Replaced by a first-order Markov-chain forecaster (P(next flag \| current flag), fitted on training rows only) with residual and surprise features. | Fixed. It gives the same results as plain XGBoost (holdout PR-AUC 0.411 vs 0.411), so it adds nothing. |
| 4 | ROC-AUC below 0.5 | Cause: models overfit the training years. Depth-6 / 300-tree XGBoost gave dev ROC 0.48; depth-1 / 50 trees / min_child_weight 500 gives 0.70 (chosen on dev folds only). Random Forest changed from depth 14 to depth 4 with min_samples_leaf 200. | Mostly fixed: holdout ROC-AUC is 0.63 to 0.72 for every model. One value is still below 0.5 (AE+XGBoost without 44/32, dev fold 2: 0.29). |
| 5 | Fixed 0.5 threshold, uncalibrated probabilities | Two alternatives were tried and rejected: F1-optimal on a validation period (thresholds near 0, 40% false alarms) and a 1% false-alarm budget (validation scores saturated, thresholds near 1, recall about 0). | Not fixed. Threshold-free metrics (PR-AUC, ROC-AUC) are the headline; F1 at 0.5 and the oracle F1 (an upper bound) are also reported. |
| 6 | Headline score mostly measures lost signal | Added PR-AUC for Anomaly vs Normal only (Communication Gap rows removed), no-model baseline rules, and an event-caught table. | Reported honestly, see below. |

Also fixed: the event-caught table had corrupted column labels (a Series was formatted into a string).

## Results (2007 holdout, not used for any choice)

| Model | Features | PR-AUC | ROC-AUC | F1 @0.5 | Best-possible F1 | Comm. Gap recall |
|---|---|---|---|---|---|---|
| XGBoost | w/o 44,32 | 0.411 | 0.718 | 0.116 | 0.631 | 0.745 |
| Markov+XGBoost | w/o 44,32 | 0.411 | 0.718 | 0.116 | 0.631 | 0.745 |
| AE+RandomForest | w/o 44,32 | 0.196 | 0.625 | 0.114 | 0.362 | 0.362 |
| AE+XGBoost | w/o 44,32 | 0.204 | 0.629 | 0.120 | 0.361 | 0.744 |

Dev folds 1-2 mean PR-AUC (w/o 44,32): Markov+XGBoost 0.199, XGBoost 0.175, AE+RF 0.121, AE+XGBoost 0.092. Chance level is about 0.02.

## What the results honestly say

* **The models rank abnormal moments better than chance** (holdout ROC-AUC 0.63 to 0.72, PR-AUC 0.2 to 0.4 against a 0.017 chance level).
* **A no-model rule beats them.** "Any of the channels = 1" scores holdout F1 0.62 (precision 0.82, recall 0.50, false alarms 0.2%). The best any model reaches is F1 0.12 at 0.5, or 0.63 with an oracle threshold, which merely ties the rule.
* **They do not detect the real fault.** PR-AUC for Anomaly vs Normal on the 2007 holdout is 0.006 to 0.010 for every model. Their score comes from lost-signal (Communication Gap) periods.
* **Only 5 Anomaly events** exist (one in the holdout, one a 6-row sliver), so none of this is statistical proof.
* XGBoost and Markov+XGBoost are identical in practice, so the Markov features add nothing.

## Not done

* **BiLSTM was not re-run.** Its existing results are unchanged and untouched. It simply has not been run on the corrected 6-channel setup; `esa_models_fixed.ipynb` can do that (about 25 minutes). Not re-running says nothing about its quality.
* `Phase3_final.pptx` was not updated with these results, as requested.
