# Dashboard

The Streamlit app is a read-only presentation layer for the completed Hillstrom experiment analysis. It reads the generated result tables under `reports/tables/` and does not load `data/raw/` or execute any analysis scripts.

## Run locally

From the project root, install the project requirements in your Python environment, then run:

```bash
streamlit run dashboard/app.py
```

The dashboard uses Streamlit, pandas, and Plotly. The result CSVs must be present under `reports/tables/`; the raw customer dataset is not needed to view the dashboard.

## Sections

- **Experiment overview:** assignment counts and descriptive outcomes by randomized arm.
- **Campaign impact:** Phase 3 ITT estimates, confidence intervals, Holm-adjusted p-values, and spend robustness results.
- **Customer segments:** Phase 4 primary, secondary, and history-segment sensitivity families; p90–p10 contrasts; simultaneous max-t curves; and direct subgroup estimates.
- **Findings and interpretation:** distinguishes spend as the primary outcome, secondary exploratory outcomes, and incremental spending from profit.

The dashboard formats and filters stored estimates. It does not recalculate statistical estimates. Missing files or malformed tables produce an explanatory message in the app.
