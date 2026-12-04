# Irish BER Reliability under Geographic and Temporal Shift

Research code and prediction artifacts accompanying:

**Reliability of Irish building energy rating prediction under geographic and temporal shift: Calibration, uncertainty, and validation**

Fateme Sadat Razavi · Hamidreza Sabetghadam Moghadam · Jatin Nathwani · Madjid Soltani

## Overview

This project examines whether machine-learning predictions of Irish Building Energy Ratings (BER) remain reliable when applied to different counties and assessment years. It evaluates discrimination, probability calibration, and conformal prediction together, with particular attention to class imbalance and geographic clustering.

The central question is whether strong ranking performance translates into reliable probabilities and prediction sets under distribution shift. The analyses compare raw and calibrated predictions, frozen and rolling temporal models, and different approaches to uncertainty assessment.

## Prediction task

The binary target uses the **historical BER grading scale**:

| Label | Rating group | Interpretation |
|---|---|---|
| `0` | A1–B2 | B2 or better; minority class in the study |
| `1` | B3–G | Below B2; majority class in the study |

Predicted probability `p` refers to **below B2**. Metrics for the B2-or-better class use the corresponding probability `1 − p`.

The source cohort contains 709,056 filtered EPC records; 656,882 Existing ratings form the primary study population. Small Area codes (`SA_Code`) support grouped allocation and uncertainty assessment. The models reconstruct recorded rating categories from assessment information; this study does not estimate measured energy consumption or the causal effect of retrofits.

## Study workflow

1. **Audit and prepare the data.** Check source provenance, eligibility, missingness, target construction, and excluded leakage-related variables.
2. **Develop the prediction models.** Fit XGBoost and comparison models using geographically grouped development splits.
3. **Calibrate probabilities and construct prediction sets.** Compare calibration methods and evaluate cluster-based conformal uncertainty.
4. **Evaluate geographic transfer.** Apply the fitted pipeline to Cork, Dublin, and Galway; conduct a separate leave-one-county-out sensitivity analysis.
5. **Evaluate temporal transfer.** Compare frozen and rolling models across assessment years and examine sensitivity to overlap rules.
6. **Summarize performance and interpretation.** Report discrimination, calibration, prediction-set coverage, and feature-importance stability.

The manuscript also reports controlled supplementary analyses. These should be distinguished from the original pipeline when comparing training budgets, allocation rules, and coverage estimates.

## Repository structure

```text
Irish_BER_B2/
├── scripts/                    # Analysis entry points and figure generator
├── src/ber_b2/                 # Reusable modelling and evaluation modules
├── models/ber_b2/              # Saved internal model and split manifest
└── outputs/ber_b2/             # Processed data and record-level predictions
    ├── stage_01_data_audit/
    ├── stage_02_internal/
    ├── stage_02c_temporal_validation/
    ├── stage_02c_temporal_validation1/
    ├── stage_03_uncertainty/
    └── stage_04_external_counties/
```

The `stage_02c_temporal_validation1` directory contains the overlap-allowed temporal sensitivity predictions; it is separate from the main temporal evaluation.

### Analysis entry points

| Script | Purpose |
|---|---|
| [run_01_data_quality_ber_b2.py](scripts/run_01_data_quality_ber_b2.py) | Data audit and preparation |
| [run_02_train_xgboost_internal_ber_b2.py](scripts/run_02_train_xgboost_internal_ber_b2.py) | Internal model development |
| [run_02b_split_seed_sensitivity_ber_b2.py](scripts/run_02b_split_seed_sensitivity_ber_b2.py) | Split-seed sensitivity |
| [run_02c_temporal_validation_ber_b2.py](scripts/run_02c_temporal_validation_ber_b2.py) | Frozen and rolling temporal validation |
| [run_03_calibrate_conformal_ber_b2.py](scripts/run_03_calibrate_conformal_ber_b2.py) | Probability calibration and conformal prediction |
| [run_04_evaluate_external_counties_ber_b2.py](scripts/run_04_evaluate_external_counties_ber_b2.py) | External county evaluation |
| [run_04b_evaluate_final_rating_sensitivity_ber_b2.py](scripts/run_04b_evaluate_final_rating_sensitivity_ber_b2.py) | Final-rating sensitivity |
| [run_04c_leave_one_county_out_sensitivity.py](scripts/run_04c_leave_one_county_out_sensitivity.py) | Leave-one-county-out analysis |
| [run_05_shap_stability_ber_b2.py](scripts/run_05_shap_stability_ber_b2.py) | SHAP stability analysis |
| [run_06_collect_ber_b2_results.py](scripts/run_06_collect_ber_b2_results.py) | Result collection |
| [make_figures.py](scripts/make_figures.py) | Journal figure generation |

## Guide for editors and reviewers

For inspection of the deposited predictions, start with these artifacts:

| Evaluation | Location |
|---|---|
| Internal split assignments and model probabilities | [Internal evaluation directory](outputs/ber_b2/stage_02_internal/sa_code_grouped/) |
| Frozen temporal predictions, 2019–2021 | [Frozen evaluation directory](outputs/ber_b2/stage_02c_temporal_validation/frozen_2019_2021_ceiling10000/) |
| Rolling temporal predictions, 2018–2021 | [Rolling evaluation directory](outputs/ber_b2/stage_02c_temporal_validation/rolling_2018_2021_ceiling10000/) |
| Overlap-allowed temporal sensitivity | [Sensitivity directory](outputs/ber_b2/stage_02c_temporal_validation1/rolling_2018_2021_overlap_allowed/) |
| Calibrated predictions, conformal sets, and fitted calibration bundle | [Uncertainty directory](outputs/ber_b2/stage_03_uncertainty/sa_code_grouped/) |
| External county predictions | [Geographic evaluation directory](outputs/ber_b2/stage_04_external_counties/pre_specified/) |

Use the final manuscript and Supplementary document supplied with the journal submission to identify the relevant population, model, and protocol for each reported result. Minority-class record coverage and simultaneous coverage of all records in a cluster are different quantities and should be assessed separately.

## Obtaining the repository and large files

Install Git and [Git LFS](https://git-lfs.com/), then run:

```bash
git lfs install
git clone https://github.com/Fateme9977/Irish_BER_B2.git
cd Irish_BER_B2
git lfs pull
git lfs ls-files
```

The processed Parquet dataset and external county prediction CSV are tracked with Git LFS. Confirm that these files contain the actual data rather than small text pointer files before reading them. Use a clone with LFS retrieval for these artifacts.

## Reproduction status and execution

The current repository provides analysis code, saved model artifacts, split manifests, and several prediction datasets. **A complete, pinned environment and the frozen analysis-plan configuration are not yet included in this repository snapshot.** In particular, scripts that use `configs/final_analysis_plan.json` require that file. Supplementary analysis scripts and all supporting aggregate outputs are also not present here. The deposited files therefore support inspection and selected result recomputation, while complete end-to-end reproduction requires the matching research package.

For a full rerun, obtain the exact dependency specification, analysis plan, source data, and supplementary inputs associated with the manuscript. Run scripts from the repository root and use their command-line help to inspect required arguments:

```bash
# After installing the matching research environment:
python scripts/run_01_data_quality_ber_b2.py --help
python scripts/run_02_train_xgboost_internal_ber_b2.py --help
python scripts/run_03_calibrate_conformal_ber_b2.py --help
```

Keep model fitting, probability calibration, conformal calibration, and evaluation inputs distinct according to the analysis protocol. Record the repository commit, input hashes, configuration, and software versions for each rerun. Inspection of saved predictions and retraining a model are separate reproduction tasks.

### Figure generation

The figure generator exports **PNG and PDF**, uses **Times New Roman**, and defaults to **1,000 dpi** for PNG output. It requires the corresponding aggregate inputs under `figures/data/` and `submission_revision/results/`, which are not included in the current repository snapshot.

Once those inputs and the matching environment are available:

```bash
python scripts/make_figures.py --output-dir figures --dpi 1000
```

If Times New Roman is not installed system-wide, provide a directory containing licensed font files with `--font-dir`. The script requires this font rather than silently substituting another typeface.

## Data provenance

The source is the published, filtered Irish EPC dataset available from [Mendeley Data, DOI: 10.17632/hxpmt994js.1](https://doi.org/10.17632/hxpmt994js.1).

Related publications describe the [filtered dataset](https://doi.org/10.1016/j.dib.2025.111281) and the [data-validation methodology](https://doi.org/10.1016/j.enbuild.2024.114774). This workflow starts from the publisher-filtered dataset rather than repeating the original distribution-based filtering. Consult the source deposit for its data-use and attribution terms.

## Interpretation and citation

Geographic and temporal shift can affect probability calibration and class-specific coverage even when discrimination remains strong. Conformal coverage estimates must be interpreted in the context of their allocation protocol and exchangeability assumptions. `SA_Code` represents an area, not a unique property identifier.

When using this work, cite the accompanying manuscript, the source dataset, and the relevant methodological publications. Until a final article DOI is available, identify the manuscript by its title and authors above, and cite this repository with the **specific commit identifier and access date** used in the analysis.
