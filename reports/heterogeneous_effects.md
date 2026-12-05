# Phase 4 — Heterogeneous treatment effects

## Design and scope

This phase estimates whether randomized email-assignment ITT effects vary with pre-treatment customer characteristics. Each contrast is fit separately: Mens E-Mail versus No E-Mail and Womens E-Mail versus No E-Mail. No opening effect is estimated. All rows in each relevant pair are retained, including zero-spend rows; no propensity matching, outcome-based filtering, trimming, or winsorization is used. The Phase 3 ATE analysis and outputs are unchanged.

The primary HTE model uses `log1p(history)` as the continuous historical-spending feature, alongside `recency`, `newbie`, `mens`, `womens`, `channel`, and `zip_code`. The sensitivity model replaces `log1p(history)` with categorical `history_segment`; both purchase-history encodings are never present in one model. Categorical references are selected from pre-outcome feature frequencies: `{'newbie': '0', 'mens': '0', 'womens': '0', 'channel': 'Web', 'zip_code': 'Surburban', 'history_segment': '1) $0 - $100'}`.

## Model and inference

For each pair and outcome, OLS estimates a linear conditional mean model with all approved pre-treatment main effects and treatment interactions. It uses HC3 heteroscedasticity-robust covariance. `spend` remains untransformed and includes zero-spend customers. `conversion` and `visit` use a linear-probability form, so effects are risk differences. A robust joint Wald chi-square test tests each moderator's full interaction block.

Primary continuous predictors are centered/scaled; `history` is transformed with `log1p` before scaling. Category indicators use a precomputed reference. Interaction coefficients describe conditional differences in treatment effects. The two continuous-feature p90–p10 effects are reported as effect-size contrasts with HC3 intervals; under this linear model they are equivalent to the interaction-coefficient tests, so no duplicate p-values are reported.

## Declared testing families

- Primary spend: 14 moderator omnibus tests plus 14 categorical/binary reference contrasts = **28 tests**, Holm adjusted.
- Secondary conversion and visit: 28 omnibus tests plus 28 categorical/binary reference contrasts = **56 tests**, Benjamini–Hochberg adjusted at q = 0.10.
- History-segment sensitivity: **14 spend tests** (two history-segment omnibus tests plus 12 non-reference category contrasts), Holm adjusted; **28 secondary tests** (four omnibus tests plus 24 non-reference category contrasts across conversion and visit), Benjamini-Hochberg q = 0.10. Only history-segment omnibus and category-contrast tests enter these sensitivity families. They remain separate from the primary and secondary families.

The complete test-level estimates, raw and adjusted p-values/q-values, and contrast confidence intervals are in [`tables/hte_hypothesis_tests.csv`](tables/hte_hypothesis_tests.csv). Continuous p90–p10 effect sizes are in [`tables/hte_continuous_effects.csv`](tables/hte_continuous_effects.csv).

## Continuous-feature simultaneous bands

For each continuous curve, the grid spans the pairwise sample's 5th to 95th percentile with 31 points. At each grid point, the fitted treatment effect averages counterfactual predictions over the pair's observed distribution of the other features. Bands use a stratified row bootstrap with 1,000 repetitions per pair/specification, resampling separately within email and No Email arms and preserving arm sizes. Every replicate refits the full model for all three outcomes.

Studentization is exactly `t_b(x) = (tau_b(x) - tau_hat(x)) / SE_boot(tau_hat(x))`, where `SE_boot` is the across-replicate standard deviation at that grid point. The 95th percentile of each replicate's maximum absolute t statistic over the grid defines a simultaneous band for that curve. These bands are simultaneous over each displayed grid, not across all curves.

The analysis performed **4,000 unique model-bootstrap refits**: 4,000 successful and 0 failed. Since each refit supplies multiple outcome-feature curves, curve-specific accounting totals **18,000 attempted, 18,000 successful, and 0 failed replicate results** across the 18 curves. Status counts are `{'ok': 18}`. Failed fits are recorded in [`tables/hte_bootstrap_failures.csv`](tables/hte_bootstrap_failures.csv); if a model bootstrap has any failed fit, its bands are withheld rather than computed after silently discarding failures. Per-curve counts and statuses are in [`tables/hte_bootstrap_status.csv`](tables/hte_bootstrap_status.csv); pointwise curve values and simultaneous bounds are in [`tables/hte_bootstrap_bands.csv`](tables/hte_bootstrap_bands.csv).

## Subgroup estimates and interpretation

Natural binary/categorical subgroups are summarized with arm counts, outcome means/rates, event counts, direct randomized subgroup effects, and pointwise 95% intervals in [`tables/hte_subgroup_estimates.csv`](tables/hte_subgroup_estimates.csv). Sparse cells are identified when an arm has no positive spend or no outcome events; all event counts and intervals are shown. No arbitrary outcome-driven cutoff or group pooling is used.

Significance in one subgroup and non-significance in another is not evidence that effects differ. Heterogeneity claims require the reported direct interaction or reference-contrast tests and the corresponding adjusted p-value/q-value. No targeting recommendations are made from unstable estimates.

### Family-adjusted findings

Primary spend tests passing Holm-adjusted alpha 0.05:
- No tests passed the prespecified family-adjusted threshold.

Secondary tests passing BH q = 0.10:
- Mens Email vs No Email, visit, mens (omnibus_interaction_wald, all interaction terms for feature jointly equal zero): adjusted p/q = 0.0001311.
- Mens Email vs No Email, visit, womens (omnibus_interaction_wald, all interaction terms for feature jointly equal zero): adjusted p/q = 0.0001311.
- Mens Email vs No Email, visit, mens (reference_category_effect_contrast, 1 vs 0): adjusted p/q = 0.0001311; estimate 0.06295, 95% CI [0.03454, 0.09136].
- Mens Email vs No Email, visit, womens (reference_category_effect_contrast, 1 vs 0): adjusted p/q = 0.0001311; estimate 0.06438, 95% CI [0.03588, 0.09288].
- Womens Email vs No Email, conversion, newbie (omnibus_interaction_wald, all interaction terms for feature jointly equal zero): adjusted p/q = 0.06073.
- Womens Email vs No Email, conversion, newbie (reference_category_effect_contrast, 1 vs 0): adjusted p/q = 0.06073; estimate 0.004255, 95% CI [0.001078, 0.007433].
- Womens Email vs No Email, visit, womens (omnibus_interaction_wald, all interaction terms for feature jointly equal zero): adjusted p/q = 0.0001311.
- Womens Email vs No Email, visit, womens (reference_category_effect_contrast, 1 vs 0): adjusted p/q = 0.0001311; estimate 0.06272, 95% CI [0.03528, 0.09015].

History-segment spend sensitivity tests passing its separate Holm alpha 0.05:
- No tests passed the prespecified family-adjusted threshold.

History-segment secondary sensitivity tests passing its separate BH q = 0.10:
- No tests passed the prespecified family-adjusted threshold.

Continuous p90–p10 effect-size estimates:
- primary_log1p_history, Mens Email vs No Email, spend, recency: p90–p10 effect difference = -0.1609, 95% CI [-0.9006, 0.5787]. No separate p-value is assigned.
- primary_log1p_history, Mens Email vs No Email, conversion, recency: p90–p10 effect difference = 0.0006241, 95% CI [-0.004061, 0.005309]. No separate p-value is assigned.
- primary_log1p_history, Mens Email vs No Email, visit, recency: p90–p10 effect difference = -0.009815, 95% CI [-0.02711, 0.007477]. No separate p-value is assigned.
- primary_log1p_history, Mens Email vs No Email, spend, history: p90–p10 effect difference = 0.2354, 95% CI [-0.8297, 1.3]. No separate p-value is assigned.
- primary_log1p_history, Mens Email vs No Email, conversion, history: p90–p10 effect difference = 0.003202, 95% CI [-0.002926, 0.009329]. No separate p-value is assigned.
- primary_log1p_history, Mens Email vs No Email, visit, history: p90–p10 effect difference = 0.003756, 95% CI [-0.01815, 0.02566]. No separate p-value is assigned.
- sensitivity_history_segment, Mens Email vs No Email, spend, recency: p90–p10 effect difference = -0.1482, 95% CI [-0.8885, 0.5921]. No separate p-value is assigned.
- sensitivity_history_segment, Mens Email vs No Email, conversion, recency: p90–p10 effect difference = 0.0007374, 95% CI [-0.003983, 0.005458]. No separate p-value is assigned.
- sensitivity_history_segment, Mens Email vs No Email, visit, recency: p90–p10 effect difference = -0.00989, 95% CI [-0.0273, 0.007516]. No separate p-value is assigned.
- primary_log1p_history, Womens Email vs No Email, spend, recency: p90–p10 effect difference = -0.1362, 95% CI [-0.7999, 0.5275]. No separate p-value is assigned.
- primary_log1p_history, Womens Email vs No Email, conversion, recency: p90–p10 effect difference = 0.001099, 95% CI [-0.003184, 0.005382]. No separate p-value is assigned.
- primary_log1p_history, Womens Email vs No Email, visit, recency: p90–p10 effect difference = 0.008579, 95% CI [-0.008041, 0.0252]. No separate p-value is assigned.
- primary_log1p_history, Womens Email vs No Email, spend, history: p90–p10 effect difference = -0.5184, 95% CI [-1.516, 0.4797]. No separate p-value is assigned.
- primary_log1p_history, Womens Email vs No Email, conversion, history: p90–p10 effect difference = -0.002684, 95% CI [-0.008158, 0.002789]. No separate p-value is assigned.
- primary_log1p_history, Womens Email vs No Email, visit, history: p90–p10 effect difference = -0.005279, 95% CI [-0.02634, 0.01578]. No separate p-value is assigned.
- sensitivity_history_segment, Womens Email vs No Email, spend, recency: p90–p10 effect difference = -0.04614, 95% CI [-0.7058, 0.6135]. No separate p-value is assigned.
- sensitivity_history_segment, Womens Email vs No Email, conversion, recency: p90–p10 effect difference = 0.001528, 95% CI [-0.002775, 0.00583]. No separate p-value is assigned.
- sensitivity_history_segment, Womens Email vs No Email, visit, recency: p90–p10 effect difference = 0.009579, 95% CI [-0.007119, 0.02628]. No separate p-value is assigned.

## Limitations

Spending is highly sparse and right-skewed; positive-spend/conversion counts in each campaign-control pair are limited, and subdivision increases uncertainty. HC3 standard errors do not eliminate model misspecification or low support. Bootstrap bands depend on row-level resampling; the dataset has 6,562 rows identical to earlier full rows and no customer identifier, so row independence cannot be verified. Findings describe this randomized experiment only. Campaign costs and contribution margins are unavailable, so spend effects are not profit estimates.

## Reproducibility

Run `python -m src.heterogeneous_effects` from the project root. The default bootstrap seed is 20261209; each model uses a documented deterministic offset. Output figures show point estimates and simultaneous bands. The CSV tables preserve the family membership and multiplicity method for every test.

For binary moderators, the omnibus interaction test and reference-category contrast test are mathematically equivalent one-degree-of-freedom tests. Both are retained as specified in the analysis plan, but they do not represent independent evidence.