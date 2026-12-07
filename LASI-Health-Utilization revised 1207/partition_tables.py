"""Missing values for each predictor (table S1) and participant characteristics by partition (table S2b).

python partition_tables.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/tables
"""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
from core import partitions
from run_revision import prepare

p = argparse.ArgumentParser()
for k in ('processed', 'source', 'out'):
    p.add_argument(f'--{k}', type=Path, required=True)
p.add_argument('--seed', type=int, default=20261123)
p.set_defaults(design=None)
args = p.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
d = prepare(args)

# table S1: no recorded value (numeric) or an unknown or missing category (categorical), analytic cohort
feats = []
for line in open(Path(__file__).resolve().parent / 'feature_set.txt', encoding='utf-8'):
    m = re.match(r'^([DSH]): (.*)', line.strip())
    if m:
        feats += [x.strip() for x in m.group(2).split(',')]
rows = []
for f in feats:
    s = d[f]
    n = int(s.isna().sum()) if pd.api.types.is_numeric_dtype(s) else int(s.astype(str).eq('Unknown or missing').sum() + s.isna().sum())
    rows.append(dict(variable=f, missing=n, pct=100 * n / len(d)))
pd.DataFrame(rows).to_csv(args.out / 'S1_missing.csv', index=False)

# table S2b: survey-weighted % in each household-grouped partition
train, val, test = partitions(d.hhid.to_numpy(), args.seed)
CHAR = [
    ('Age 45-59 years', lambda x: x.age.between(45, 59)),
    ('Age 60-74 years', lambda x: x.age.between(60, 74)),
    ('Age 75 years or older', lambda x: x.age.ge(75)),
    ('Female', lambda x: x.gender.eq('2 Female')),
    ('Rural residence', lambda x: x.residence.astype(str).eq('1.0')),
    ('Scheduled caste', lambda x: x.caste.eq('Scheduled caste')),
    ('Scheduled tribe', lambda x: x.caste.eq('Scheduled tribe')),
    ('Other backward class', lambda x: x.caste.eq('Other backward class')),
    ('Lowest MPCE quintile', lambda x: x.MPCE_quintile_label.eq('Lowest')),
    ('Highest MPCE quintile', lambda x: x.MPCE_quintile_label.eq('Highest')),
    ('Northeast region', lambda x: x.region.eq('Northeast')),
    ('No schooling', lambda x: x.education.eq('No')),
    ('Diagnosed hypertension', lambda x: x.hypertension_self.eq(1)),
    ('Outpatient care (outcome)', lambda x: x.outpatient_care_num.gt(0)),
    ('Hospitalization (outcome)', lambda x: x.inpatient_care_num.gt(0)),
]
out = []
for label, fn in CHAR:
    r = {'characteristic': label}
    for name, idx in {'Training': train, 'Validation': val, 'Evaluation': test}.items():
        x = d.iloc[idx]
        r[name] = 100 * float(np.average(fn(x).astype(float), weights=x.indiaindividualweight))
    out.append(r)
pd.DataFrame(out).to_csv(args.out / 'S2b_partition_characteristics.csv', index=False)
print(pd.DataFrame(out).round(1).to_string(index=False))
