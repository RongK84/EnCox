# Data-Enriched Proportional Hazards Regression: Learning How Much to Borrow (Python code)

This repository contains the Python code for the paper *Data-Enriched Proportional Hazards Regression: Learning How Much to Borrow*.
The method, EnCox, combines a small target cohort with a larger auxiliary cohort in a Cox model.
It maximises the sum of the two cohort-specific log partial likelihoods with a ridge penalty on the difference between the regression coefficients of the two cohorts.

The package `encox/` implements the estimator and its tuning rules, and it does not read or write any files.
The scripts reproduce the simulation study, the four two-cohort applications and the proportional-hazards diagnostics of the paper.
Running them generates the figures, the bodies of the computed tables and a file of LaTeX macros for the computed numbers quoted in the text.

## Files

| File | Contents |
|---|---|
| `encox/likelihood.py` | Breslow log partial likelihood of one cohort, with its gradient and information |
| `encox/fitting.py` | Newton–Raphson fits: one cohort, stratified pooling, EnCox with ridge and adaptive-ridge penalties, shared-baseline variant; adaptive-ridge weights |
| `encox/tuning.py` | Grid of λ values, focused cross-validation, enrichment weight, bias-adjusted plug-in rule, focused degrees of freedom |
| `encox/inference.py` | Wald test of transportability, sandwich standard errors |
| `paths.py` | Locations of `data/`, `results/` and `output/` |
| `datasets.py` | Reading the data, endpoints, covariates and standardisation for the four applications |
| `simulation.py` | Experiments 1 to 4 of the simulation study (Section 5 and Appendix A.6) |
| `sim_settings.py` | Additional settings of the simulation study: sample size, covariate types and censoring (Section 5.2 and Appendix A.7) |
| `baseline_construction.py` | The construction of Section 2.2 with a common baseline hazard, used only as a comparison in the simulations |
| `sim_baseline.py` | Simulation of the baseline hazard problem (Proposition 1 and Appendix A.8) |
| `stein_rho.py` | The constant ρ of Proposition 3 for the prediction loss of the simulation study (Section 5.2) |
| `applications.py` | The four applications (Section 6): full-data fits, nested cross-validation and the selection rule |
| `ph_tests.py` | Grambsch–Therneau tests of proportional hazards for all pairs (Appendix A.9) |
| `report/` | Figures, table bodies and macros: `sim.py` (simulation study), `gbsg.py` (Section 6.1), `pairs.py` (Sections 6.2 and 6.3), `ph.py` (Appendix A.9), `common.py` (shared style and helpers) |
| `make_outputs.py` | Runs the modules in `report/` and writes `output/` |
| `requirements.txt` | Python packages and the versions used to check the results |
| `LICENSE` | MIT License |

## Requirements

The code needs Python 3.11 or later with numpy, scipy, pandas, matplotlib and lifelines.
It was checked with Python 3.13.3 on Windows 11 and the package versions in `requirements.txt`:

```
pip install -r requirements.txt
```

With these versions, running all scripts from scratch reproduces the computed tables and numbers of the paper, up to Monte Carlo error in the simulations.

## Data

The data are not included.
All six data sets are distributed with the R package `survival` (Therneau, https://CRAN.R-project.org/package=survival).
Save each of them as a CSV file in a folder `data/` next to the scripts:

| File | Data set in `survival` | Rows | Used in |
|---|---|---|---|
| `data/gbsg.csv` | `gbsg` | 686 | Section 6.1, target cohort |
| `data/rotterdam.csv` | `rotterdam` | 2982 | Section 6.1, auxiliary cohort |
| `data/pbc.csv` | `pbc` | 418 | Section 6.2 |
| `data/mgus.csv` | `mgus` | 241 | Section 6.3, target cohort |
| `data/mgus2.csv` | `mgus2` | 1384 | Section 6.3, auxiliary cohort |
| `data/nwtco.csv` | `nwtco` | 4028 | Section 6.3 |

Each file has a header row and one row per patient, without row names.
Columns keep the names and codes of the package.
Factors are written as their labels (for example `<=20`, `20-50` and `>50` for `size` in `rotterdam`), and missing values are written as `NA`.
The original sources of the data are cited in the paper.

## Reproducing the results

The scripts find `data/`, `results/` and `output/` relative to their own location, so they can be started from any directory.
Run them in this order:

```
python simulation.py exp1 1000
python simulation.py exp2 1000
python simulation.py exp3 1000
python simulation.py exp4 1000
python sim_settings.py 1000
python sim_baseline.py 1000
python stein_rho.py
python applications.py gbsg 20
python applications.py pbc 20
python applications.py mgus 20
python applications.py nwts 20
python ph_tests.py
python make_outputs.py
```

`make_outputs.py` needs the results of all other scripts and the files in `data/`. It reads the data for Table 5 and for four numbers that describe the GBSG and Rotterdam cohorts.
The other scripts do not depend on each other and can run in parallel. `sim_settings.py` uses all processor cores and is best run on its own.
`simulation.py` and `sim_settings.py` save their results after every setting. If a run stops, the same command resumes it and keeps the finished settings.
`sim_baseline.py` runs six settings one after the other. A setting can also be run on its own, for example `python sim_baseline.py 1000 2` for the setting with index 2. The two settings with 200000 auxiliary subjects use 200 replications instead of 1000.
`applications.py gbsg` runs the primary analysis of Section 6.1 and its two sensitivity analyses. The sensitivity analyses use half the number of outer repetitions.

Run times were measured on a desktop PC with 16 logical cores. All independent scripts other than `sim_settings.py`, and the six settings of `sim_baseline.py`, ran at the same time, each with one thread (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`).
This run took about 75 minutes, and `sim_settings.py` took about 20 minutes on its own.
Experiment 1 took 74 minutes, and Experiments 2 to 4 took 23, 33 and 43 minutes. The settings of `sim_baseline.py` took between 10 seconds and 19 minutes. Every other script finished within 5 minutes.

All random numbers come from `numpy.random.default_rng` with fixed seeds.
The simulations use seeds 11, 22, 33 and 44 for Experiments 1 to 4 and seed 55 for `sim_baseline.py`, with one stream per setting. `sim_settings.py` uses seed 66, with one stream per replication. `stein_rho.py` uses seed 88.
In the applications, the cross-validation of the full-data fits uses `default_rng(8)` and the nested cross-validation uses `default_rng(2026)`.

## Outputs and the paper

Intermediate results are written to `results/`.
`make_outputs.py` writes the figures, tables and numbers used in the paper to `output/`:

| Paper | File in `output/` | Computed from |
|---|---|---|
| Figure 1 | `figures/fig_sim_bias.pdf` (and `.eps`) | Experiment 1 |
| Figure 2 | `figures/fig_sim_ratio.pdf` (and `.eps`) | Experiment 2 |
| Figure 3 | `figures/fig_rd_gamma.pdf` (and `.eps`) | `applications.py gbsg` |
| Figure 4 | `figures/fig_rd_path.pdf` (and `.eps`) | `applications.py gbsg` |
| Figure 5 | `figures/fig_pbc.pdf` (and `.eps`) | `applications.py pbc` |
| Table 2 | `tables/tab_sim_exp3.tex` | Experiment 3 |
| Table 3 | `tables/tab_sim_base_joint.tex` | Experiment 3 |
| Table 4 | `tables/tab_sim_exp4.tex` | Experiment 4 |
| Table 5 | `tables/tab_rd_char.tex` | `data/gbsg.csv`, `data/rotterdam.csv` |
| Table 6 | `tables/tab_rd_coef.tex` | `applications.py gbsg` |
| Table 7 | `tables/tab_rd_perf.tex` | `applications.py gbsg` |
| Table 8 | `tables/tab_pbc_coef.tex` | `applications.py pbc` |
| Table 9 | `tables/tab_pairs.tex` | `applications.py` for all four pairs |
| Table 10 | `tables/tab_sim_exp1.tex` | Experiment 1 |
| Table 11 | `tables/tab_sim_settings.tex` | `sim_settings.py` |
| Table 12 | `tables/tab_sim_base_root.tex` | `sim_baseline.py` |
| Table 13 | `tables/tab_ph.tex` | `ph_tests.py` |
| Computed numbers in the text | `numbers.tex` | all scripts |

Table 1 compares the method with data-enriched linear regression and is not computed.
The table files contain the rows of each table. The column headings and captions are in the paper.
The paper prints risk ratios below one in bold and arranges Table 13 horizontally.
`numbers.tex` defines LaTeX macros for computed numbers quoted in the text, grouped by the part of the paper.

## Implementation notes

- The penalty λ‖γ‖² (λ Σ w_j γ_j² for the adaptive ridge) is on the scale of the total log partial likelihood. The candidate values of λ are log-spaced from 0.01 to 50(n_S + n_B): 18 values in the simulations and the nested cross-validation, and 30 values for the full-data fits. Stratified pooling (λ = ∞) is also a candidate, except for the shared-baseline variant in Experiment 3.
- All methods in an experiment are computed on the same replications. The Monte Carlo standard errors of the risk ratios account for this pairing.
- EnCox uses the Breslow approximation for ties. The proportional-hazards tests in `ph_tests.py` use lifelines, which applies the Efron approximation.
- In every application the covariates are standardised with the mean and standard deviation of the target cohort.
- `applications.selection_rule` implements the selection rule of Section 6.1.1.

## Licence

The code is released under the MIT License (see `LICENSE`).
