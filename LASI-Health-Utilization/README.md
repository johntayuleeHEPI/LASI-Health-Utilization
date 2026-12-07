# LASI fairness mitigation

Hi! This repository has the analysis code for our paper *Machine Learning Fairness–Accuracy Trade-Offs and Bias Mitigation in Classifying Healthcare Utilization Among Older Adults in India* (BMJ Digital Health & AI, manuscript bmjdh-2026-000294).

We can't share the LASI data here. You can request LASI Wave 1 from the International Institute for Population Sciences (IIPS). Once you have it, prepare the input files described below, put them in `data/`, and run the scripts in order.

## What you'll need

- Python 3.12 or newer (we used 3.14.3), then `pip install -r requirements.txt`
- Three input files in `data/`:

| File | One row per | Contents |
|---|---|---|
| `data/analysis_ready.csv` | respondent | `prim_key`, `hhid`, `indiaindividualweight`, `outpatient_care_num`, `inpatient_care_num`, `systol`, `diastol`, and the predictors listed in `feature_set.txt` |
| `data/lasi_source_items.csv` | respondent | raw LASI items: `prim_key`, `stateid`, `dm003`, `dm005`, `dm012`, `dm013`, `hc002`, `hc003`, `hc005`, `hc006`, `hc007`, `hc202`, `hc302` |
| `data/raw/lasi_w1a_ind_bm.dta` | respondent | the LASI Wave 1 individual file, used only by `cohort_flow.py` for the participant-flow counts |

How the main variables are defined:

- `outpatient_care_num`: number of outpatient visits in the past 12 months (Harmonized LASI `r1mdvtim1y`; equal to HC302 where recorded, and 0 for respondents who reported no provider at HC003).
- `inpatient_care_num`: number of overnight hospital admissions in the past 12 months (Harmonized LASI `r1hsptim1y`; equal to HC202 where recorded, and 0 for respondents not routed to HC202, mostly those reporting no facility visit at HC002).
- Each outcome is 1 for a count of at least one.
- Caste comes from DM012 and DM013 (`audit_sources.caste_categories`): scheduled caste, scheduled tribe, other backward class, none of these, no caste or tribe, and unknown or missing.
- The analytic cohort keeps respondents aged 45 or older who answered the interview themselves (not by proxy), with both outcome counts, a household ID and a positive survey weight (64,018 people in our data).

`build_analysis_dataset.py` (with `preprocessing.py`) shows how we built `analysis_ready.csv` from a derived LASI respondent file. If your files live somewhere else, change the paths in `config.py`. Everything is written to `results/`.

## Running it

Run these from the repository folder, in this order. The first step is the slow one.

```bash
mkdir -p data results/extra

# 1. main analysis: six model families, household-grouped splits, all mitigation settings, 2,000 bootstrap draws
python primary_run.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/primary

# 2. calibration, matched workloads, feature blocks, measured blood pressure, score-permutation reference
python finish_analysis.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --primary results/primary --out results/extra/analysis_additions

# 3. SHAP before and after consumption-targeted reweighing
python shap_compare.py results data/analysis_ready.csv data/lasi_source_items.csv results/extra/SHAP_mpce_complete

# 4. constrained (in-processing) learner, for the selected models and for logistic regression, and its spillover
python exp_b_constrained_balanced.py selected
python exp_b_constrained_balanced.py
python exp_f_constrained_spillover.py

# 5. sensitivity analyses
python run_revision.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/unweighted --household-clusters --unweighted-training --seed 20261123
python compare_training_weights.py results/primary results/unweighted results/training_weight_contrast.csv
python run_revision.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/repeat_20261124 --household-clusters --standard-benchmark --bootstrap 0 --seed 20261124
python run_revision.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/repeat_20261125 --household-clusters --standard-benchmark --bootstrap 0 --seed 20261125
python run_revision.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/repeat_20261126 --household-clusters --standard-benchmark --bootstrap 0 --seed 20261126
python exp_a_split_comparison.py
python exp_d_care_linked.py

# 6. participant flow, tables and figures
python cohort_flow.py
python build_supp_tables.py
python summaries.py
python figures_main.py results data/analysis_ready.csv data/lasi_source_items.csv results/figures
python figures.py results results/figures
```

`OUTPUT_MAP.csv` lists which script and output file produce each table and figure in the paper.

Want to check that things are wired up first? `python -m unittest test_core test_audit_extra` runs small hand-calculated checks in about a second, and `python verify_outputs.py results/primary` checks the main outputs once step 1 has finished.

## A few notes

- Seeds are fixed (20261123 for the main split, cross-validation and bootstrap), so you should get our numbers if your input files match ours.
- Households are always kept together across training, validation and evaluation.
- If you have LASI primary sampling unit and stratum identifiers, `run_revision.py` takes a `--design` file (`prim_key,psu,stratum`) and switches to a PSU bootstrap within strata.
- Shared tables hide counts below 10.

Questions or spotted a bug? Please open an issue. We're happy to help!
