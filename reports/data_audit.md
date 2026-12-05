# Phase 2 — Data audit and exploratory analysis

## Purpose and scope

This audit documents the Hillstrom experiment data before causal estimation. It validates the file structure, describes customer and outcome distributions, compares observed outcomes across the three randomized assignment arms, and summarizes baseline feature balance. Group outcome comparisons in this report are descriptive EDA only; they are not presented as causal treatment-effect estimates. The original CSV was read only and was not altered.

## Source and reproducibility

- Source: `data/raw/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`
- Re-run the audit from the project root with `python src/data_audit.py` after installing the project's dependencies.
- The script reads the source and writes summary CSVs to `reports/tables/` and SVG figures to `reports/figures/`.
- The audit uses pandas and NumPy; it does not perform causal estimation, significance testing, or deduplication.

## File and schema checks

| Check | Result |
|---|---:|
| Rows / columns | 64,000 / 12 |
| Column names | Match expected Hillstrom schema |
| Missing values | 0 across all columns |
| Unexpected assignment labels | None |
| Assignment groups | Three expected arms |
| Invalid `visit` or `conversion` values | None; both are binary 0/1 |
| Negative `spend` values | None |
| Maximum observed `spend` | 499 |
| Exact repeated full rows | 6,562 rows match an earlier identical 12-column record |

The repeated full rows are not enough to identify duplicate customers: there is no customer identifier in the file, and distinct customers may share all recorded values. The audit therefore retains every row. Do not deduplicate without independent documentation establishing that these are repeated customer records.

The three continuous/integer-valued measures `recency`, `history`, and `spend` are numeric; the treatment label, history band, zip code type, and channel are categorical strings. `mens`, `womens`, `newbie`, `visit`, and `conversion` are binary integer columns. Full per-column types and unique counts are in [`tables/data_schema.csv`](tables/data_schema.csv); outcome checks are in [`tables/outcome_validation.csv`](tables/outcome_validation.csv).

## Assignment groups

| Assignment | Customers | Share |
|---|---:|---:|
| No E-Mail | 21,306 | 33.29% |
| Mens E-Mail | 21,307 | 33.29% |
| Womens E-Mail | 21,387 | 33.42% |

The arm sizes are nearly equal, consistent with the stated three-arm randomized design. The assignment column is `segment`. Future ITT comparisons should preserve these original assignments and compare each email arm separately with No E-Mail.

## Customer characteristics

- `recency` ranges from 1 to 12, with median 6 and mean 5.76.
- `history` ranges from 29.99 to 3,345.93; its median is 158.11 and mean is 242.09, indicating a right-skewed purchase-history measure.
- The numeric `history` field and categorical `history_segment` both describe purchase history. They should be treated as related encodings, not automatically entered together in the same interaction model.
- The history bands are ordered from `1) $0 - $100` through `7) $1,000 +`; the lowest band is the largest (about 35.7% of customers), and the highest band is the smallest (about 2.0%).
- `mens` and `womens` are each 1 for roughly 55% of customers; `newbie` is 1 for about 50%.
- Channel is mainly Phone and Web, each representing about 44% of customers; Multichannel represents about 12%.
- `zip_code` has three levels. The source spells one value `Surburban`; it is preserved as recorded rather than silently recoded.

Detailed counts and within-arm proportions for the profile variables are in [`tables/customer_profile_by_group.csv`](tables/customer_profile_by_group.csv). Overall numeric distributions and percentiles are in [`tables/numeric_distributions.csv`](tables/numeric_distributions.csv).

## Outcomes and distributions

Spending is highly zero-inflated and right-skewed: the median and 90th percentile are both zero, the 99th percentile is zero, and the maximum is 499. Only 578 customers (0.90%) have positive spend. In this file, the positive-spend share equals the conversion rate in each arm. Visits are more frequent (9,394 customers; 14.68%). This structure makes it important to retain mean spend as the primary economic outcome while reporting its uncertainty carefully in the later randomized analysis; medians alone would hide the mean contribution from the sparse positive tail.

| Assignment | Mean spend | SD spend | Median spend | Positive spend / conversion | Visit rate |
|---|---:|---:|---:|---:|---:|
| No E-Mail | 0.653 | 11.588 | 0 | 0.573% | 10.617% |
| Mens E-Mail | 1.423 | 17.754 | 0 | 1.253% | 18.276% |
| Womens E-Mail | 1.077 | 15.116 | 0 | 0.884% | 15.140% |

These raw arm summaries are included to understand the data and guide later estimation. The differences above are **not** inferential results and should not be used as final causal claims. The later primary analysis will estimate randomized ITT effects with confidence intervals and statistical inference, treating spend as primary and conversion and visit as secondary outcomes.

![Observed spend distribution by assignment group](figures/spend_distribution.svg)

![Observed outcome summaries by assignment group](figures/outcomes_by_group.svg)

![Customer profile composition by assignment group](figures/customer_profile.svg)

## Baseline feature balance

Balance is summarized descriptively using standardized mean differences (SMD) for numeric and binary variables and the maximum absolute level-specific standardized difference for categorical variables. In the two primary email-versus-control comparisons, the largest categorical absolute SMD is 0.0164 for `history_segment` in Mens vs No E-Mail, and 0.0143 for `history_segment` in Womens vs No E-Mail. Across all three pairwise arm comparisons, including Mens vs Womens, the largest categorical absolute SMD is 0.0169 for `channel` in Mens vs Womens. Numeric and binary SMDs are all below 0.009 in absolute value. These small descriptive differences are consistent with well-balanced randomized arms.

Balance checks describe the realized sample; they do not determine whether randomization is accepted, and they are not a reason to match or discard observations. The balance table records the category level attaining each categorical maximum, its signed SMD, and its absolute value. Detailed values are in [`tables/baseline_balance.csv`](tables/baseline_balance.csv).

## Readiness and next phase

The data are structurally suitable for the planned randomized ITT analysis: assignment labels and counts are coherent, required outcomes are present and valid, and no fields are missing. Before causal estimation, retain all 64,000 randomized observations, define the two email-versus-control contrasts, and prespecify spend as primary. Use only pre-assignment customer features for any precision adjustment or heterogeneity analysis. Keep EDA group summaries separate from causal estimates in all reports and the future Streamlit dashboard.

No campaign cost or contribution margin fields are available. Any eventual spend effect will represent estimated incremental spending, not profit.
