# Roadmap

This project is a completed analytics case study. The roadmap below shows how it could become a stronger product analytics system with richer data.

## Now

- Keep the pipeline reproducible from raw CSV files.
- Keep the memo, dashboard, SQL, notebooks, and processed outputs aligned.
- Keep the ML section framed as interpretation, not production prediction.

## Next

- Add a small CI job that runs the pipeline on sample raw data.
- Add a data dictionary for the processed datasets.
- Add a dashboard usage note for opening the local HTML artifact safely from GitHub.
- Add a more explicit limitations section around observational bias and static snapshots.
- Add a notebook or script that compares memo claims against generated metrics.

## Later

- Add time-series data for ratings, reviews, installs, and release updates.
- Add event-level retention or funnel data if available.
- Compare app behavior before and after major updates.
- Add revenue or monetization data to support stronger product prioritization.
- Publish the dashboard through a hosted static site if the data license allows it.

## Done Criteria For A Production Analytics Version

- Data refresh is automated and versioned.
- Every headline result is generated from a checked script.
- The dashboard can be rebuilt without manual notebook steps.
- Limitations and data-source assumptions are visible next to each major insight.
- Stakeholder recommendations are tied to measurable product levers.
