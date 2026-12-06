# Causal Marketing Analysis: Hillstrom Email Experiment

A reproducible causal marketing analysis of the Hillstrom Email Marketing experiment. The project estimates how assigning customers to a Men's Email or Women's Email campaign affected customer spending and engagement, then explores whether effects vary across customer segments.

## Business problem

Marketing teams need to know whether an email campaign changes customer behavior, which customers respond to each campaign, and where future campaign effort may be most useful. Comparing campaign recipients with customers who were not emailed can answer these questions when the assignment is randomized and analyzed according to the original assignment.

This project treats the data as a randomized experiment and uses **intention-to-treat (ITT)** as its primary approach. ITT estimates the effect of campaign assignment, regardless of whether a customer opened or read an email. The dataset contains campaign assignment, not email opens, so email-opening effects cannot be estimated here.

## Dataset

The project uses the Hillstrom MineThatData E-Mail Analytics DataMiningChallenge dataset, stored locally at:

`data/raw/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`

The dataset contains 64,000 customers, 12 columns, three randomized assignment groups, customer features, and three outcomes:

- **Assignment groups:** Men's Email (21,307), Women's Email (21,387), and No Email (21,306)
- **Primary outcome:** `spend`
- **Secondary outcomes:** `conversion` and `visit`
- **Customer features:** `recency`, `history_segment`, `history`, `mens`, `womens`, `zip_code`, `newbie`, and `channel`

The original CSV is treated as read-only source data. It should not be edited in place. The `data/raw/` directory is excluded from Git tracking; users must provide the dataset locally to reproduce the analysis.

## Objectives

1. Estimate the average causal effect of assignment to Men's Email versus No Email and Women's Email versus No Email.
2. Make spending the primary outcome, with conversion and visit as secondary outcomes.
3. Quantify uncertainty with confidence intervals and statistical tests, and account for multiple comparisons where appropriate.
4. Identify plausible treatment-effect differences across pre-campaign customer segments using interpretable regression interactions.
5. Validate estimates and segment findings before considering more flexible heterogeneous-effect methods.
6. Present the findings and limitations in a Streamlit dashboard.
7. Translate evidence into marketing recommendations while distinguishing incremental spending from profit.

## Methodology

### 1. Data audit and experiment checks

The original CSV is loaded without modifying it. The audit checks the schema, row counts, assignment labels, missingness, outcome ranges, and pre-treatment feature balance across randomized groups.

### 2. Randomized average treatment effects and inference

ITT effects are estimated as differences in average outcomes for each campaign arm versus No Email:

- Men's Email versus No Email
- Women's Email versus No Email

The primary estimand is the difference in mean `spend`. Differences in `conversion` and `visit` are secondary. The analysis reports effect sizes, confidence intervals, and p-values.

Because assignment is randomized, direct treatment-control comparisons are the primary design. Propensity score matching is not required for these estimates. Covariate-adjusted regression using only pre-treatment features may be reported as a precision-oriented secondary analysis.

### 3. Interpretable heterogeneous treatment effects

Phase 4 uses treatment-by-feature interactions in regression to investigate whether campaign effects vary across pre-treatment customer features. It reports uncertainty and distinguishes confirmatory testing from exploratory findings.

Causal forests are not part of the completed analysis. They may be considered later, with held-out evaluation to limit overfitting and data leakage.

### 4. Validation and robustness

The project checks assignment counts and coding, feature balance, model specification, and sensitivity to reasonable inference choices. Segment recommendations would require sample splitting or cross-fitting and evaluation on held-out randomized data.

### 5. Reporting and dashboard

The reports summarize overall and segment estimates with uncertainty, clear comparison definitions, and plots that show effect sizes rather than only significance labels. The interactive Streamlit presentation is documented below.

## Data audit

The read-only audit and exploratory analysis is documented in [`reports/data_audit.md`](reports/data_audit.md).

Run it from the project root:

```bash
python src/data_audit.py
```

The outputs describe data quality, customer profiles, outcome distributions, and baseline balance. They are descriptive and do not estimate causal effects.

## Causal analysis — Phase 3

The randomized ITT analysis is documented in [`reports/causal_estimation.md`](reports/causal_estimation.md).

Run it from the project root:

```bash
python -m src.causal_inference
```

It estimates separate Men's Email versus No Email and Women's Email versus No Email effects, using `spend` as primary and `conversion` and `visit` as secondary outcomes.

The script writes reproducible estimates to `reports/tables/itt_estimates.csv` and a confidence-interval plot to `reports/figures/itt_effects.svg`. It includes Welch inference, Holm adjustment, a stratified bootstrap for spending, and separate pairwise randomization sensitivity tests.

## Heterogeneous treatment effects — Phase 4

Phase 4 investigates whether the randomized assignment ITT effect varies across pre-treatment customer features.

Run it from the project root:

```bash
python -m src.heterogeneous_effects
```

The primary specification uses centered/scaled `recency` and `log1p(history)`, plus `newbie`, `mens`, `womens`, `channel`, and `zip_code`. It fits separate Men's Email versus No Email and Women's Email versus No Email regressions for `spend` (primary), `conversion`, and `visit` (secondary), including feature main effects and treatment interactions.

HC3 covariance supports robust interaction-block Wald tests and prespecified reference contrasts. `history_segment` replaces `log1p(history)` only in a separately reported sensitivity specification.

### Multiple-testing procedures

The testing families are prespecified:

- **Primary spend:** 28 tests with Holm adjustment.
- **Primary-model secondary outcomes:** 56 tests with Benjamini-Hochberg adjustment at q = 0.10.
- **History-segment sensitivity — spend:** 2 `history_segment` omnibus tests plus 12 non-reference category contrasts, giving 14 tests with Holm adjustment.
- **History-segment sensitivity — conversion and visit:** 4 `history_segment` omnibus tests plus 24 non-reference category contrasts, giving 28 tests with Benjamini-Hochberg adjustment at q = 0.10.

Only `history_segment` tests enter the sensitivity testing families.

For binary moderators, the omnibus interaction test and reference-category contrast test are mathematically equivalent one-degree-of-freedom tests. Both are retained as specified in the analysis plan, but they do not represent independent evidence.

Continuous-feature p90-p10 effect differences are reported with confidence intervals but no duplicate p-values.

### Bootstrap uncertainty

The script uses a stratified bootstrap within each pairwise assignment arm for simultaneous max-t bands on continuous-feature treatment-effect curves. It records attempted, successful, and failed replicate counts. Any failed replicate makes the associated model's bands unavailable rather than silently dropping failures.

The default uses 1,000 replicates per model and a fixed seed. For a shorter smoke run, pass `--bootstrap-reps 20`; use the default for the documented analysis.

### Generated Phase 4 outputs

- [`reports/heterogeneous_effects.md`](reports/heterogeneous_effects.md): model, testing families, bootstrap accounting, findings, and limitations.
- `reports/tables/hte_hypothesis_tests.csv`: raw and adjusted HTE tests.
- `reports/tables/hte_model_coefficients.csv`: coefficients and HC3 standard errors.
- `reports/tables/hte_continuous_effects.csv`: p90-p10 continuous effect-size contrasts and intervals.
- `reports/tables/hte_bootstrap_bands.csv`, `hte_bootstrap_status.csv`, and `hte_bootstrap_failures.csv`: simultaneous bands and replicate accounting.
- `reports/tables/hte_subgroup_estimates.csv`: subgroup arm counts, outcome summaries, direct effects, intervals, and sparse-cell flags.
- `reports/figures/hte_*.svg`: continuous-feature simultaneous-band and subgroup-effect figures.

Subgroup significance differences alone are not interpreted as heterogeneity; conclusions rely on direct adjusted interaction and contrast tests. These are exploratory segment effect estimates, not targeting or profitability recommendations. `spend` effects are incremental spending and cannot be interpreted as profit without campaign-cost and contribution-margin data.

Causal forests remain future work.

## Streamlit dashboard - Phase 6

The dashboard presents the completed Phase 2–4 outputs and does not load the raw customer CSV or rerun analysis.

Run from the project root:

```bash
streamlit run dashboard/app.py
```

It includes the experiment overview, campaign ITT estimates, customer-segment HTE findings, interactive simultaneous-band curves, subgroup estimates, and business interpretation. It reads the existing `reports/tables/*.csv` outputs and displays missing or malformed inputs with a user-facing error. Plotly provides interactive charts.

Dashboard files:

- `dashboard/app.py`: page layout, navigation, controls, and section rendering.
- `dashboard/data_loader.py`: allowlisted table loading and schema/value validation.
- `dashboard/components.py`: reusable Plotly figures and formatting helpers.
- `dashboard/README.md`: dashboard-specific run and data-source notes.

The application is a read-only presentation layer. Statistical values come from generated tables; the figures only format and visualize those stored values.

## Business interpretation and limitations

Estimated incremental spending is the average difference in observed spend caused by campaign assignment under this experiment. It is **not profit**. The dataset does not provide campaign costs or contribution margins, so the analysis cannot determine net profit or an optimal budget allocation by itself.

Causal interpretation depends on the randomized assignment being valid, outcomes being measured consistently, and there being no material interference between customers. Results describe this experiment and its measurement window; applying them to other populations, campaigns, or time periods requires care.

## Project structure

```text
.
├── dashboard/          # Streamlit presentation layer
│   ├── app.py
│   ├── components.py
│   ├── data_loader.py
│   └── README.md
├── data/
│   ├── processed/      # Reserved for derived data
│   └── raw/            # Local source CSV; excluded from Git
├── notebooks/          # Reserved for future exploration
├── reports/
│   ├── figures/        # Generated figures
│   ├── tables/         # Generated result tables
│   ├── data_audit.md
│   ├── causal_estimation.md
│   └── heterogeneous_effects.md
├── src/
│   ├── data_audit.py
│   ├── causal_inference.py
│   └── heterogeneous_effects.py
├── tests/
│   ├── test_causal_inference.py
│   └── test_heterogeneous_effects.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Reproducibility

Run commands from the project root. The raw input remains unchanged, and derived outputs can be regenerated from that input.

Run the test suite with:

```bash
python -m unittest discover -s tests -v
```

Run the analysis scripts in order:

```bash
python src/data_audit.py
python -m src.causal_inference
python -m src.heterogeneous_effects
```

Launch the dashboard after the generated tables are available:

```bash
streamlit run dashboard/app.py
```

The analyses use fixed random seeds for resampling. The project is designed for a standard laptop and does not require distributed computing.

## Environment

Install the packages listed in `requirements.txt` to reproduce the analysis in a local Python environment. The analysis uses pandas and NumPy, with additional dependencies specified in the requirements file.
