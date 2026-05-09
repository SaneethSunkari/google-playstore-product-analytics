# Changelog

This changelog documents the project as an end-to-end analytics case study.

## Current

- Added roadmap and validation documentation so reviewers can see how the project would evolve beyond a finished notebook portfolio piece.
- Clarified the boundaries around observational data, local dashboard delivery, and lightweight ML interpretation.

## v0.4 - Portfolio Packaging

- Added a polished GitHub README with headline results, dashboard preview, repo tour, and quick start.
- Added a local HTML dashboard and static preview image.
- Added a stakeholder-style product memo in Markdown and PDF form.

## v0.3 - Modeling And Segmentation

- Added RFM-style segmentation using recency, review volume, and installs.
- Added sentiment analysis and category-level sentiment comparisons.
- Added a lightweight model to interpret which app attributes are associated with clearing a 4.0+ rating threshold.

## v0.2 - SQL Analytics Layer

- Built reusable SQLite tables from cleaned app and review datasets.
- Added SQL queries for category performance, install tiers, free/paid deltas, ranked apps, and sentiment joins.
- Exported processed analytics outputs for reproducible dashboarding.

## v0.1 - Data Cleaning

- Cleaned Google Play Store app metadata and user review data.
- Standardized installs, size, price, content rating, app type, and review sentiment fields.
- Removed corrupted/unusable rows and generated repeatable processed datasets.
