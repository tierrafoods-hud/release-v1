"""Run the stages in order.

Usage: python run_all.py            stages 3 to 8, from the tables in data/
       python run_all.py --wosis    stage 2 as well, from the WoSIS file
       python run_all.py --case     the Mexican case study
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = ["02_harmonise_depths.py", "03_add_covariates.py", "04_diagnose_graphs.py", "05_compare_models.py",
          "06_when_graphs_help.py", "07_prediction_intervals.py", "08_figures_tables.py"]
CASE = [["rf_models.py", "--cv", "--compare"], ["rf_models.py", "--split", "random"], ["spatial_validation.py"],
        ["gnn_embedding.py"], ["graph_structure.py"], ["plot_graph_map.py"], ["clustering_baseline.py"], ["bn_profiles.py"],
        ["plot_bn_structure.py"], ["bn_without_water.py"]]

if "--case" in sys.argv:
    jobs = [[str(ROOT / "mexico_case" / "src" / c[0]), *c[1:]] for c in CASE]
else:
    jobs = [[str(ROOT / "scripts" / s)] for s in (["01_select_profiles.py"] if "--wosis" in sys.argv else []) + STAGES]
for job in jobs:
    print("\n>>", Path(job[0]).name, *job[1:], flush=True)
    subprocess.run([sys.executable, *job], check=True)
