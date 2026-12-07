import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_revision as rr
p = argparse.ArgumentParser()
for k in ('processed', 'source', 'out'):
    p.add_argument(f'--{k}', type=Path, required=True)
p.set_defaults(design=None, extended=True, standard_benchmark=True, unweighted_training=False, household_clusters=True, seed=20261123, bootstrap=2000, n_iter=7)
rr.run(p.parse_args())
