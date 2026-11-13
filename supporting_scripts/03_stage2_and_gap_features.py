"""Runs the availability, development-chosen threshold, Stage 2 and end-to-end experiments (Chapter 7).
Steps: (1) run 03a_availability_features.py once; (2) put research_dataset_2min.csv in this folder; (3) run this file.
It concatenates the cell sources of running_codes/fixed_run (setup and helpers, unchanged) with 03b_stage2_core.py and executes them.
Writes s2.pkl with every score and result. Design choices were fixed in advance and made on development folds 1 and 2 only;
the final fold (2007) is scored once per frozen configuration. Every variant tried is listed in VARIANTS (4 in total)."""
import os
F = "running_codes/fixed_run"      # adjust to your path
setup = open(os.path.join(F, "c_setup.py")).read().replace("THREADS = 10 ", "THREADS = 4 ")
helpers = open(os.path.join(F, "c_help.py")).read()
stubs = "\ndef draw_pipeline(*a,**k): pass\ndef report_card(*a,**k): pass\n"
core = open("03b_stage2_core.py").read().replace('SP = "/path/to/scratchpad/"', 'SP = "./"')
exec(compile(setup + helpers + stubs + core, "stage2_run", "exec"), {"__name__": "__main__", "__file__": os.path.abspath(__file__)})
