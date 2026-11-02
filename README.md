# Prediction of Abnormal Temporal Patterns in Satellite Systems Using Telemetry Data

B.Tech final-year project, Department of CSE, Amrita School of Computing, Bengaluru (23CSE399, Team 23CSEUG036).
Guide: Dr. Sanghamitra Misra. Team: Shaman K Vidyananda, Aditya Sanjay Pavale, Annamraju Pranav Sathwik.

This project builds a clean, labelled dataset from the **ESA Anomaly Dataset, Mission 3** (48 telemetry channels, 2000 to 2008),
then detects abnormal moments with a two-stage pipeline under a time-ordered, leak-aware evaluation.

- **Stage 1** separates Normal from Abnormal (Anomaly or Communication Gap). Five detectors are compared: BiLSTM, XGBoost,
  Markov chain + XGBoost, autoencoder + Random Forest, autoencoder + XGBoost.
- **Stage 2** labels every alarm as an Anomaly or a Communication Gap, without using the channel that reveals the label.

The full report is in [`report/`](report/) (PDF and Word).

## What the project found
Only five real Anomaly events exist on the nine selected channels, so the results are indicative, not statistical proof.

| Final test year (2007), without the label-revealing channels | PR-AUC | F1 at 0.5 |
|---|---|---|
| BiLSTM (corrected six-channel setup) | 0.409 | 0.631 |
| XGBoost / Markov + XGBoost | 0.411 | 0.116 |
| AE + Random Forest / AE + XGBoost | 0.196 / 0.204 | 0.114 / 0.120 |
| XGBoost + data-availability features | 0.479 | 0.116 (0.632 with a threshold chosen on the development folds) |
| No-model rule: alarm when any non-leaky channel is on | n/a | 0.624 |

- Three channels (44, 20, 32) switch on almost only during Anomalies, so a model can read the label from them. They are excluded from the headline results.
- A first BiLSTM run on channels chosen with knowledge of 2007 reached PR-AUC 0.654. On the corrected setup it is 0.409.
- No model beats the one-line rule. The 2007 Anomaly is on channels that the corrected setup leaves out, so no six-channel model can see it.
- Stage 2 labels the large 2005 Anomaly with recall 0.996 and precision 0.92, and labels 2007 gaps with precision 0.98, but it was trainable on one development fold only.

## Repository layout
```
report/       Final report (PDF, DOCX), all figures, optional certificate/declaration pages
pipeline/     Data preparation: validation, zero-order-hold alignment, label projection, correlation analysis
              (codes.py, make_2min_dataset.py, checker.py, ...) plus labels.csv, anomaly_types.csv, channels.csv
modelling/    Cell sources of the five models (cells/), numbered scripts (scripts/), notebooks, compressed datasets (data/)
results/      Result tables as CSV (corrected run, BiLSTM re-run, availability/threshold, Stage 2, end-to-end, selection log)
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd modelling
unzip data/research_dataset_2min.csv.zip                 # 2,106,000 rows x 11 columns
python scripts/01_rerun_corrected_models.py               # XGBoost, Markov+XGBoost, AE+RF, AE+XGBoost (a few minutes, CPU)
python scripts/04_rerun_bilstm_six_channels.py            # BiLSTM, about 40 minutes on CPU
```
Stage 2 runs from the repo alone: the derived availability features ship in `modelling/data/availability_features_ch45_ch33.npz`.
Rebuilding them from the raw channel files is optional (see Data below):
```bash
python scripts/03a_availability_features.py               # optional: rebuild the availability features from the raw samples
python scripts/03_stage2_and_gap_features.py              # availability, dev-chosen threshold, Stage 2, end to end
```
`scripts/02_extra_analyses.py` reproduces the label-projection spot checks and the event-level alarm view
(unzip `data/research_dataset_final.csv.zip` first). Seeds are fixed, so with the default 10 threads the four corrected models reproduce the stored
results in `results/corrected_run_model_results.csv` to within 1e-15. The autoencoder models change slightly with another CPU
thread count (set `ESA_THREADS`); the XGBoost models do not. The stored BiLSTM results used 6 threads.

## Data
The ESA Anomaly Dataset is public (Zenodo, licence **CC BY 3.0 IGO**, attribution required): https://zenodo.org/records/12528696
(DOI 10.5281/zenodo.12528696). The record holds three archives: `ESA-Mission1.zip` (3.8 GB), `ESA-Mission2.zip` (4.1 GB) and
`ESA-Mission3.zip` (3.7 GB). This project uses only Mission 3: 48 channels, January 2000 to January 2008, mostly binary on/off
flags sampled about every 15.5 seconds, with expert-labelled Anomalies, Rare Events, Communication Gaps and Invalid Segments.

The two compressed research datasets in `modelling/data/` (derived from nine of the 48 channels) are enough to rerun the models
and Stage 2. Rebuilding them from scratch needs the raw channel archives, which are too large for GitHub:

1. Download `ESA-Mission3.zip` from the Zenodo record above and unpack it. (A newer version of the record exists; check that the
   file layout still matches before relying on it.)
2. Put the channel files (`channel_1.zip` to `channel_48.zip`) into `pipeline/channels/`. Only nine are read by the pipeline:
   channels 45, 43, 44, 21, 19, 20, 33, 31 and 32 (about 670 MB).
3. `cd pipeline && python codes.py` builds the one-minute dataset; `python make_2min_dataset.py` or the every-second-row step in
   `dataset_inspection.ipynb` gives the two-minute version.

## Citation of the dataset
G. De Canio, K. Kotowski, C. Haskamp, "ESA Anomaly Dataset," Zenodo, 2024, doi:10.5281/zenodo.12528696.
K. Kotowski et al., "European Space Agency benchmark for anomaly detection in satellite telemetry," arXiv:2406.17826, 2024.

## Licence
Code: MIT (see `LICENSE`). The report and figures are the team's own work. The derived datasets in `modelling/data/` come from the ESA Anomaly Dataset and keep its licence (CC BY 3.0 IGO); cite the dataset when you reuse them.
