# Validation And Boundaries

This project is an analytics case study built from public Google Play Store datasets. It demonstrates the workflow from messy data to decision-ready insight.

## What Has Been Validated

- Raw app metadata and review data can be cleaned into reusable processed datasets.
- SQL queries reproduce category, install-tier, free/paid, app-ranking, and sentiment analyses.
- The dashboard and memo are built from processed outputs rather than hand-written claims.
- Headline metrics are stored in `data/processed/project_metrics.json`.
- The ML component is framed as feature interpretation around a 4.0+ rating threshold.

## What Is Not Claimed

- The data is observational and does not prove causality.
- Review sentiment is a proxy, not a full user-research program.
- Installs and reviews are proxy signals, not event-level product analytics.
- The model is not intended for production rating prediction.
- The dashboard is a local portfolio artifact, not a live BI deployment.

## Review Scenarios

1. Read the headline findings in the README.
2. Open the local dashboard from `dashboard/local_dashboard.html`.
3. Review the stakeholder memo in `memo/product_memo.md`.
4. Inspect the SQL files under `sql/`.
5. Run `python3 scripts/project_pipeline.py` after placing the raw Kaggle files in `data/raw/`.

## Next Validation Steps

- Add a script that verifies every README headline metric from generated outputs.
- Add a data dictionary for processed fields.
- Add a lightweight sample-data mode for CI.
- Add a public-hosted dashboard only if the dataset license and artifact size make that practical.
