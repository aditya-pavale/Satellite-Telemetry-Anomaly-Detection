"""Re-runs Models 2-5 of the corrected six-channel run (XGBoost, Markov + XGBoost, AE + Random Forest, AE + XGBoost).
Run from the modelling/ folder after unzipping data/research_dataset_2min.csv.zip into it:   python scripts/01_rerun_corrected_models.py
Writes rerun.pkl (RESULTS, PREDICTIONS with the score of every test row, EXTRA). Compare RESULTS with results/corrected_run_model_results.csv:
the report states that all 24 results matched to within 1e-15."""
import os
CELLS = "cells"
read = lambda n: open(os.path.join(CELLS, n)).read()
# The stored results were produced with 10 threads. PyTorch results (autoencoders) change slightly with another thread count; set ESA_THREADS to match your CPU.
setup = read("c_setup.py").replace("THREADS = 10 ", "THREADS = %s " % os.environ.get("ESA_THREADS", "10"))
stubs = "\ndef draw_pipeline(*a,**k): pass\ndef report_card(*a,**k): pass\n"
models = "".join(read(n) for n in ("c_m2.py", "c_m3.py", "c_m4.py", "c_m5.py"))
tail = "\nimport pickle\npickle.dump(dict(RESULTS=RESULTS, PREDICTIONS=PREDICTIONS, EXTRA=EXTRA, FOLDS=FOLDS, runs=runs, y_sub=y_sub, y_abn=y_abn, TS=TS), open('rerun.pkl','wb'))\nprint('DONE')\n"
os.environ.setdefault("MPLBACKEND", "Agg")
exec(compile(setup + read("c_help.py") + stubs + models + tail, "rerun", "exec"), {"__name__": "__main__"})
