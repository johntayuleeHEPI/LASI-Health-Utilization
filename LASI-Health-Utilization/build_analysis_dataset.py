from __future__ import annotations
import argparse
from pathlib import Path
import sys
PROJECT_ROOT = Path('.')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import BuildConfig, build_analysis_dataset

def parse_args() -> argparse.Namespace:
    default_lasi_root = Path('data') / 'raw'
    parser = argparse.ArgumentParser(description='Build the compact analysis-ready LASI fairness dataset.')
    parser.add_argument('--derived', type=Path, default=default_lasi_root / 'derived_df_with_weights.csv')
    parser.add_argument('--raw-combined', type=Path, default=default_lasi_root / 'combined_data.csv')
    parser.add_argument('--raw-combined2', type=Path, default=default_lasi_root / 'combined_data2.csv')
    parser.add_argument('--out', type=Path, default=PROJECT_ROOT / 'data' / 'analysis_ready.csv')
    parser.add_argument('--audit-dir', type=Path, default=PROJECT_ROOT / 'results' / 'preprocessing_audit')
    parser.add_argument('--missing-flag-min-pct', type=float, default=0.0)
    parser.add_argument('--missing-flag-max-pct', type=float, default=0.5)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    config = BuildConfig(derived_path=args.derived, raw_combined_path=args.raw_combined, raw_combined2_path=args.raw_combined2, output_path=args.out, audit_dir=args.audit_dir, missing_flag_min_pct=args.missing_flag_min_pct, missing_flag_max_pct=args.missing_flag_max_pct)
    df = build_analysis_dataset(config)
    print(f'Wrote {config.output_path}')
    print(f'Rows: {len(df):,}; columns: {df.shape[1]:,}')
    print(f'Audit files: {config.audit_dir}')
if __name__ == '__main__':
    main()
