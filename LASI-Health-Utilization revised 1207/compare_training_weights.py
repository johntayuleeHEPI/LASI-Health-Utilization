import argparse
import json
from pathlib import Path
import pandas as pd
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('weighted', 'unweighted', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    meta = [json.loads((d / 'manifest.json').read_text()) for d in (args.weighted, args.unweighted)]
    if not meta[0]['training_weighted'] or meta[1]['training_weighted'] or meta[0]['seed'] != meta[1]['seed']:
        parser.error('Expected matched seeds and weighted then unweighted training')
    splits = [pd.read_csv(d / 'splits.csv') for d in (args.weighted, args.unweighted)]
    pd.testing.assert_frame_equal(*splits)
    how = ['outcome', 'family', 'axis', 'method', 'policy', 'metric']
    get = lambda d: pd.read_csv(d / 'fairness.csv').query("family == 'logistic' and policy == 'operating'")[how + ['estimate']]
    merged = get(args.weighted).merge(get(args.unweighted), on=how, validate='one_to_one', suffixes=('_weighted_training', '_unweighted_training'))
    merged['unweighted_minus_weighted'] = merged.estimate_unweighted_training - merged.estimate_weighted_training
    with args.out.open('x', newline='', encoding='utf-8') as file:
        merged.to_csv(file, index=False)
