# LASI fairness-accuracy trade-off analysis code

This folder contains the public analysis code for the LASI fairness-accuracy trade-off manuscript.

## Files

- `run_analysis.py`: main end-to-end analysis pipeline.
- `src/lasi_fairness/`: helper functions for preprocessing, model fitting, metrics, and fairness summaries.
- `requirements.txt`: Python package dependencies.

## Data

The analysis expects the prepared LASI analysis dataset as a CSV file. Before running the code, open `run_analysis.py` and set `DATA_PATH` to the local path of the analysis-ready CSV file.

## Run

```bash
pip install -r requirements.txt
python run_analysis.py --n-iter 20 --cv-folds 5 --bootstrap 500
```

For a quicker smoke test:

```bash
python run_analysis.py --fast
```

Outputs are written to the `outputs/` folder created next to `run_analysis.py`.
