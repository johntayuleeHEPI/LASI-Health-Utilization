import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
OUTCOMES = {'outpatient': ('outpatient_care_num', 'hc302', 'r1mdvtim1y'), 'hospitalization': ('inpatient_care_num', 'hc202', 'r1hsptim1y')}
CASTE = {'1': 'Scheduled caste', '2': 'Scheduled tribe', '3': 'Other backward class'}
WEIGHT = 'indiaindividualweight'

def read(path, usecols=None):
    return pd.read_csv(path, usecols=usecols, dtype={'prim_key': str, 'hhid': str}, low_memory=False)

def code(values):
    return values.astype('string').str.extract('^\\s*(\\d+)', expand=False)

def caste_categories(dm012, dm013):
    kind, group = (code(dm012), code(dm013))
    result = group.map(CASTE | {'4': 'None of these', '5': 'Other reported group'})
    return result.mask(kind.eq('3').fillna(False), 'No caste or tribe').fillna('Unknown or missing')
