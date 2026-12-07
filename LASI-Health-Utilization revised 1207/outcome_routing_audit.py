"""How hospitalization (HC202) was routed and coded: counts for the supplementary methods and the note to table S11c.
Needs hc002, hc003 and hc202 in the source file. Writes aggregate counts only.

python outcome_routing_audit.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/tables
"""
import argparse
import json
import re
from pathlib import Path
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
src = pd.read_csv(args.source, usecols=['prim_key', 'hc002', 'hc202'], dtype={'prim_key': str, 'hc002': 'string'}, low_memory=False)
a = d[['prim_key', 'inpatient_care_num']].merge(src, on='prim_key', how='left', validate='one_to_one')

# HC002 facility codes: 16 = none; 1 and 11-15 = health post or sub-centre, health camp, mobile unit, pharmacy,
# home visit, other; 2-10 = hospitals, health centres and clinics
ONLY_OTHER, HOSPITAL = {1, 11, 12, 13, 14, 15}, set(range(2, 11))


def facility_class(value):
    codes = {int(t) for t in re.findall(r'\d+', str(value))} if pd.notna(value) else set()
    if not codes:
        return 'hc002_missing'
    if codes == {16}:
        return 'no_facility_visit'
    if codes & HOSPITAL:
        return 'any_hospital_centre_or_clinic'
    return 'only_other_facilities' if codes <= ONLY_OTHER else 'other_codes'


a['facility'] = a.hc002.map(facility_class)
blank = a.hc202.isna()
h = pd.to_numeric(a.hc202, errors='coerce')
asked_only_other = a.facility.eq('only_other_facilities') & ~blank
_, _, test = partitions(d.hhid.to_numpy(), args.seed)
t = a.iloc[test]
res = {
    'analytic_n': int(len(a)),
    'hc202_blank': int(blank.sum()),
    'hc202_blank_by_hc002': {k: int(v) for k, v in a.loc[blank, 'facility'].value_counts().items()},
    'hc202_blank_coded_not_admitted': int((blank & a.inpatient_care_num.eq(0)).sum()),
    'outcome_equals_hc202_when_present': int((a.inpatient_care_num[~blank] == h[~blank]).sum()),
    'outcome_differs_from_hc202_when_present': int((a.inpatient_care_num[~blank] != h[~blank]).sum()),
    'only_other_facilities_asked_hc202': {'n': int(asked_only_other.sum()), 'admitted': int((asked_only_other & h.ge(1)).sum())},
    'evaluation_n': int(len(t)),
    'evaluation_hc202_blank_by_hc002': {k: int(v) for k, v in t.loc[t.hc202.isna(), 'facility'].value_counts().items()},
}
(args.out / 'hc202_routing.json').write_text(json.dumps(res, indent=1) + '\n', encoding='utf-8')
print(json.dumps(res, indent=1))
