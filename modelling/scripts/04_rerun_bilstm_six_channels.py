"""Re-runs the BiLSTM on the corrected six-channel setup (about 40 minutes on a 6-thread CPU).
Needs research_dataset_2min.csv in this folder. Writes bilstm.pkl with RESULTS, PREDICTIONS and EXTRA."""
import os
F = "cells"      # run from the modelling/ folder
setup = open(os.path.join(F, "c_setup.py")).read().replace("THREADS = 10 ", "THREADS = %s " % os.environ.get("ESA_THREADS", "6"))  # the stored BiLSTM results used 6 threads
helpers = open(os.path.join(F, "c_help.py")).read(); m1 = open(os.path.join(F, "c_m1.py")).read()
stubs = "\ndef draw_pipeline(*a,**k): pass\ndef report_card(*a,**k): pass\n"
tail = '\nimport pickle\npickle.dump(dict(RESULTS=RESULTS, PREDICTIONS=PREDICTIONS, EXTRA=EXTRA), open("bilstm.pkl","wb"))\n'
exec(compile(setup + helpers + stubs + m1 + tail, "bilstm_run", "exec"), {"__name__": "__main__", "__file__": os.path.abspath(__file__)})
