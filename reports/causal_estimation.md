# Phase 3 — Randomized ITT effects

## Design and estimands

This analysis follows the randomized assignment and retains all 64,000 observations, including customers with zero spend. It estimates intention-to-treat effects for two separate comparisons: Mens E-Mail versus No E-Mail and Womens E-Mail versus No E-Mail. Effects are treatment-arm means minus the No E-Mail mean. No propensity score matching, trimming, winsorization, or log transformation is used.

`spend` is the primary outcome. `conversion` and `visit` are secondary outcomes. Binary effects are risk differences and are shown in percentage points; spend effects are mean spend units per assigned customer. These are estimated incremental outcome effects, not profit. Campaign cost and contribution margin are not in the dataset.

## Primary outcome: spend

The point estimate is the difference in sample means. Standard errors use Welch's unequal-variance formula, with Welch-Satterthwaite degrees of freedom for the two-sided t test and pointwise 95% confidence interval. Raw p-values test a zero mean difference. Holm adjustment is applied across the two primary campaign contrasts. The intervals below are pointwise 95% intervals; the Holm p-values control family-wise error for the two primary tests.

| Comparison | n (email / control) | Mean (email / control) | Effect | SE | 95% CI | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mens Email vs No Email | 21,307 / 21,306 | 1.4226 / 0.6528 | 0.7698 | 0.1452 | [0.4851, 1.0545] | <0.0001 | <0.0001 |
| Womens Email vs No Email | 21,387 / 21,306 | 1.0772 / 0.6528 | 0.4244 | 0.1303 | [0.1690, 0.6799] | 0.0011 | 0.0011 |

### Sparse-spend robustness analyses

Spending is zero-inflated and right-skewed. The mean remains the target estimand. A stratified nonparametric percentile bootstrap independently resamples customers within each comparison arm and preserves its sample size. It uses 5,000 repetitions, seed 20261205, and reports a pointwise 95% interval:

- **Mens Email vs No Email:** raw pairwise randomization p = 0.0001; Holm-adjusted across the two spend contrasts = 0.0002. Stratified bootstrap 95% percentile CI = [0.4951, 1.0496].
- **Womens Email vs No Email:** raw pairwise randomization p = 0.0011; Holm-adjusted across the two spend contrasts = 0.0011. Stratified bootstrap 95% percentile CI = [0.1660, 0.6816].

The randomization analysis is a **pairwise sensitivity test of the sharp null** that assignment had no effect on any customer's spend for the given email-versus-control pair. For each comparison, assignment labels are permuted only within those two arms, preserving their original sample sizes; the other email arm is excluded from that permutation. The Monte Carlo p-value uses the plus-one correction with 9,999 permutations and seed 20261206. Holm adjustment is across the two pairwise randomization p-values. This sharp-null test is not a test of a zero average treatment effect under heterogeneous individual effects.

### Numerical and degenerate-input behavior

Statistical helpers reject non-finite observations, invalid sample sizes, invalid probabilities, and non-integer or out-of-range binary success counts. Empty bootstrap and randomization arms raise clear errors. Welch inference returns a zero-width interval and p = 1 when both arms have zero variance and equal means; it raises a clear error when both variances are zero but the means differ, because a Welch t statistic is undefined in that case. Student t two-sided p-values are computed from the direct survival probability. If a positive tail is smaller than the representable floating-point range, the helper returns the smallest positive float rather than zero.

## Secondary outcomes

For `conversion` and `visit`, effects are differences in proportions. Standard errors use the unpooled binomial variance; confidence intervals use the Newcombe method based on separate Wilson score intervals; raw p-values use two-sided pooled two-proportion score tests. Holm adjustment is applied across the four secondary campaign-by-outcome tests. Estimates and intervals are:

### Conversion

| Comparison | n (email / control) | Rate (email / control) | Effect | SE | 95% CI | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mens Email vs No Email | 21,307 / 21,306 | 0.0125 / 0.0057 | 0.6805 pp | 0.0921 pp | [0.5014, 0.8641] pp | <0.0001 | <0.0001 |
| Womens Email vs No Email | 21,387 / 21,306 | 0.0088 / 0.0057 | 0.3111 pp | 0.0823 pp | [0.1502, 0.4745] pp | 0.0002 | 0.0002 |

### Visit

| Comparison | n (email / control) | Rate (email / control) | Effect | SE | 95% CI | Raw p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mens Email vs No Email | 21,307 / 21,306 | 0.1828 / 0.1062 | 7.6590 pp | 0.3386 pp | [6.9953, 8.3227] pp | <0.0001 | <0.0001 |
| Womens Email vs No Email | 21,387 / 21,306 | 0.1514 / 0.1062 | 4.5233 pp | 0.3234 pp | [3.8894, 5.1574] pp | <0.0001 | <0.0001 |

## Interpretation and limits

These estimates describe the average effect of campaign assignment in this experiment and do not estimate email-opening effects. The outcomes are customer spending, conversion, and visit; no campaign costs or contribution margins are available, so incremental spending cannot be called profit. The analysis assumes the recorded randomized assignment is valid, outcomes are measured consistently, and customers do not materially interfere with one another. Resampling and permutations treat each row as a randomized customer unit. A repeated full-row audit found 6,562 rows matching an earlier identical record; because there is no customer identifier to establish whether those are duplicate customers or distinct customers with identical recorded fields, all rows are retained and the row-level independence assumption cannot be verified from this file alone.

## Reproducibility

Run `python -m src.causal_inference` from the project root. The default seeds are 20261205 for bootstrap resampling and 20261206 for pairwise randomization inference. The analysis writes `reports/tables/itt_estimates.csv`, this report, and `reports/figures/itt_effects.svg`. The exact resampling counts and per-comparison seeds are included in the results table.
