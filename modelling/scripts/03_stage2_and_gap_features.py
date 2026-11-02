"""Runs the availability, development-chosen threshold, Stage 2 and end-to-end experiments (Chapter 7).
Steps: (1) run 03a_availability_features.py once (needs the raw channel zips), or skip it: the derived features ship in data/availability_features_ch45_ch33.npz and are unpacked automatically; (2) put research_dataset_2min.csv in this folder; (3) run this file.
It concatenates the cell sources of running_codes/fixed_run (setup and helpers, unchanged) with 03b_stage2_core.py and executes them.
Writes s2.pkl with every score and result. Design choices were fixed in advance and made on development folds 1 and 2 only;
the final fold (2007) is scored once per frozen configuration. Every variant tried is listed in VARIANTS (4 in total)."""
import os
# If the raw channel files are not available, unpack the derived availability features that ship with the repo.
if not os.path.exists("av_channel_45_age.npy") and os.path.exists("data/availability_features_ch45_ch33.npz"):
    import numpy as np
    z = np.load("data/availability_features_ch45_ch33.npz")
    for k in z.files: np.save(k + ".npy", z[k])
F = "cells"      # run from the modelling/ folder
setup = open(os.path.join(F, "c_setup.py")).read().replace("THREADS = 10 ", "THREADS = %s " % os.environ.get("ESA_THREADS", "4"))
helpers = open(os.path.join(F, "c_help.py")).read()
stubs = "\ndef draw_pipeline(*a,**k): pass\ndef report_card(*a,**k): pass\n"
core = open(os.path.join("scripts", "03b_stage2_core.py")).read()
exec(compile(setup + helpers + stubs + core, "stage2_run", "exec"), {"__name__": "__main__", "__file__": os.path.abspath(__file__)})
