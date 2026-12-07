from pathlib import Path

PROCESSED_CSV = Path("data/analysis_ready.csv")
SOURCE_CSV = Path("data/lasi_source_items.csv")
RAW_INDIVIDUAL_DTA = Path("data/raw/lasi_w1a_ind_bm.dta")
RESULTS = Path("results")

for _sub in ("figures", "tables"):
    (RESULTS / _sub).mkdir(parents=True, exist_ok=True)
