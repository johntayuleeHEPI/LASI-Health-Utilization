# LASI fairness mitigation

Hi! This repository has the analysis code for our paper *Machine Learning Fairness–Accuracy Trade-Offs and Bias Mitigation in Classifying Healthcare Utilization Among Older Adults in India* (BMJ Digital Health & AI).

We can't share the LASI data here. You can request LASI Wave 1 from the International Institute for Population Sciences (IIPS). Once you have it, prepare the two input files below, put them in `data/`, and run the scripts in order.

## What you'll need

- Python 3.12 or newer (we used 3.14.3), then `pip install -r requirements.txt`
- Two input files, one row per respondent:
  - `data/analysis_ready.csv`: `prim_key`, `hhid`, `indiaindividualweight`, `outpatient_care_num`, `inpatient_care_num`, `systol`, `diastol`, and the predictors listed in `feature_set.txt`
  - `data/lasi_source_items.csv`: raw LASI items `prim_key`, `dm003`, `dm005`, `dm012`, `dm013`, `hc002`, `hc003`, `hc202`, `hc302` (`hc002` is used only by `outcome_routing_audit.py`)

A few definitions, so your numbers match ours:

- `outpatient_care_num` is the number of outpatient visits in the past 12 months (Harmonized LASI `r1mdvtim1y`), and `inpatient_care_num` the number of overnight hospital admissions (Harmonized LASI `r1hsptim1y`). Each outcome is 1 for a count of at least one. Respondents without an HC202 entry are counted as 0; `outcome_routing_audit.py` shows which facilities they reported at HC002.
- Caste is coded from DM012 and DM013 (`audit_sources.caste_categories`).
- The analysis keeps respondents aged 45 or older who answered the interview themselves (not by proxy), with both outcome counts, a household ID and a positive survey weight.

If your files live somewhere else, change the paths in `config.py`. Everything is written to `results/`.

## Running it

Run these from the repository folder, in this order. The first step is the slow one.

```bash
mkdir -p data results/extra

# main analysis: six model families, household-grouped splits, all mitigation settings, 2,000 bootstrap draws
python primary_run.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/primary

# calibration, matched workloads, feature blocks, measured blood pressure, score-permutation reference
python finish_analysis.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --primary results/primary --out results/extra/analysis_additions

# SHAP before and after consumption-targeted reweighing
python shap_compare.py results data/analysis_ready.csv data/lasi_source_items.csv results/extra/SHAP_mpce_complete

# constrained (in-processing) learner: selected models, logistic regression, and effects on the other axes
python exp_b_constrained_balanced.py selected
python exp_b_constrained_balanced.py
python exp_f_constrained_spillover.py

# sensitivity analyses
python run_revision.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/unweighted --household-clusters --unweighted-training --seed 20261123
python compare_training_weights.py results/primary results/unweighted results/training_weight_contrast.csv
python run_revision.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/repeat_20261124 --household-clusters --standard-benchmark --bootstrap 0 --seed 20261124
python run_revision.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/repeat_20261125 --household-clusters --standard-benchmark --bootstrap 0 --seed 20261125
python run_revision.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/repeat_20261126 --household-clusters --standard-benchmark --bootstrap 0 --seed 20261126
python exp_a_split_comparison.py
python exp_d_care_linked.py

# ROC curves, subgroup gap heat map, trade-off points and SHAP for the main figures
python figures_main.py results data/analysis_ready.csv data/lasi_source_items.csv results/figures

# missing values (table S1), characteristics by partition (table S2b) and hospitalization routing (supplementary methods)
python partition_tables.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/tables
python outcome_routing_audit.py --processed data/analysis_ready.csv --source data/lasi_source_items.csv --out results/tables
```

Want to check that things are wired up first? `python -m unittest test_core test_audit_extra` runs small hand-calculated checks in about a second.

## Where the numbers come from

All paths are under `results/`.

| In the paper | Script | Results file |
|---|---|---|
| Table 1, table S8b | `primary_run.py` | `primary/descriptive.csv` |
| Table S1 (missing values), table S2b | `partition_tables.py` | `tables/S1_missing.csv`, `tables/S2b_partition_characteristics.csv` |
| Figure 1, tables S3a–S3b | `primary_run.py` | `primary/benchmark.csv`, `primary/cv_search.csv` |
| Table S2a | `primary_run.py` | `primary/splits.csv` |
| Tables S4b, S5a–S5d | `primary_run.py` | `primary/loss_weights.csv`, `primary/thresholds.csv` |
| Table S5e | `exp_b_constrained_balanced.py selected` | `exp_b_constrained_balanced_selected/constrained_mixtures.csv` |
| Figure 2, tables S6, S7, S8a, S8c, figure S3 | `primary_run.py` | `primary/fairness.csv`, `primary/subgroup_support.csv`, `primary/intersectional_metrics.csv`, `primary/baseline_threshold_sweep.csv` |
| Figure 3, tables S9a–S9f, S10, figures S4–S5 | `primary_run.py`, `exp_b_constrained_balanced.py` | `primary/fairness.csv`, `primary/decision_metrics.csv`, `primary/score_metrics.csv`, `primary/group_rates.csv`, `primary/reference_comparisons.csv`, `primary/random_reference.csv`, `exp_b_constrained_balanced_selected/`, `exp_b_constrained_balanced/` |
| Figure 4 | `figures_main.py` | `figures/` |
| Figures S2, S6, S8, tables S11c, S11e–S11f | `finish_analysis.py` | `extra/analysis_additions/` |
| Figure S7 | `shap_compare.py` | `extra/SHAP_mpce_complete/shap_aggregate.csv` |
| Table S11a | `run_revision.py --unweighted-training`, then `compare_training_weights.py` | `training_weight_contrast.csv` |
| Table S11b | `run_revision.py` (seeds 20261124–20261126) | `repeat_2026112*/fairness.csv`, `repeat_2026112*/decision_metrics.csv` |
| Table S11d | `exp_a_split_comparison.py`, `exp_d_care_linked.py` | `exp_a_split_comparison/`, `exp_d_care_linked/` |
| Table S12 | `primary_run.py`, `exp_f_constrained_spillover.py` | `primary/spillover.csv`, `exp_f_constrained_spillover/constrained_spillover.csv` |
| Table S13 | `primary_run.py` | `primary/hypothetical_net_benefit.csv` |
| Hospitalization coding (supplementary methods, note to table S11c) | `outcome_routing_audit.py` | `tables/hc202_routing.json` |

## A few notes

- Seeds are fixed (20261123 for the main split, cross-validation and bootstrap), so you should get our numbers if your input files match ours.
- Households are always kept together across training, validation and evaluation.
- If you have LASI primary sampling unit and stratum identifiers, `run_revision.py` takes a `--design` file (`prim_key,psu,stratum`) and switches to a PSU bootstrap within strata.
- Shared outputs hide counts below 10.

Questions or spotted a bug? Please open an issue. We're happy to help!
