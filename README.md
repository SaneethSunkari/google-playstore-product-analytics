<div align="center">

# Google Play Store Product Analytics

From messy app metadata and review text to product insights, SQL analysis, a stakeholder-ready dashboard, and a decision memo.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SQL](https://img.shields.io/badge/SQL-SQLite-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dashboard](https://img.shields.io/badge/Dashboard-Local%20HTML-0f766e)](dashboard/local_dashboard.html)
[![Apps](https://img.shields.io/badge/Apps_Analyzed-8%2C196-0f766e)](data/processed/apps_cleaned.csv)
[![Categories](https://img.shields.io/badge/Categories-33-1d4ed8)](data/processed/category_performance.csv)
[![Avg Rating](https://img.shields.io/badge/Avg_Rating-4.17-f59e0b)](data/processed/project_metrics.json)

[![Open Dashboard](https://img.shields.io/badge/Open-Dashboard-0f766e?style=for-the-badge)](dashboard/local_dashboard.html)
[![Read Memo](https://img.shields.io/badge/Open-Product%20Memo-111827?style=for-the-badge)](memo/product_memo.md)
[![View SQL](https://img.shields.io/badge/Open-SQL%20Queries-2563eb?style=for-the-badge)](sql/)

</div>

---

![Dashboard Preview](repo_preview.png)

## TL;DR

This project asks a product question that matters:

**What drives app quality perception, and where do star ratings fail to reflect what users are actually saying?**

I cleaned raw Google Play Store app and review data, built a reusable SQLite layer, wrote production-style SQL, ran segmentation and sentiment analysis in Python, used a lightweight ML model for interpretation, and packaged the outputs into a dashboard and memo.

## At A Glance

| Area | What This Repo Delivers |
| --- | --- |
| Business focus | Product quality perception, sentiment gaps, update cadence, install-tier performance |
| Data | App metadata + review sentiment from the Google Play Store dataset |
| Analytics stack | Python, pandas, SQL, SQLite, seaborn, scikit-learn |
| Outputs | Executed notebooks, SQL queries, processed data, dashboard, memo, figures |
| Audience | Hiring managers, recruiters, PMs, analytics interviewers |

## Headline Results

| Finding | Result | Why It Matters |
| --- | --- | --- |
| Update cadence | Apps updated in the last 3 months averaged **4.25** stars vs **4.05** for apps untouched for 2+ years | Freshness is a strong quality signal |
| Scale vs quality | Apps in the **10M+ install tier** averaged **4.32** stars vs **4.10** for apps below **100K** installs | Large products tend to sustain better rating health |
| Ratings vs sentiment | **Game** showed the biggest mismatch: **4.40** average rating but only **0.058** average sentiment | Ratings alone can hide product friction |
| Portfolio health | Only **30.5%** of apps landed in `Star Apps`; **14.8%** landed in `Declining Apps` | Portfolio segmentation helps prioritize intervention |

## Why This Project Stands Out

- It goes end to end: raw data, cleaning, SQL, Python, ML interpretation, dashboard, memo, and repo packaging.
- It is framed around a real product question instead of generic exploratory analysis.
- It keeps the ML honest: the model supports interpretation instead of pretending to be the whole project.
- It finishes with decision-ready outputs, not just notebooks.

## Project Evidence

- [Changelog](CHANGELOG.md) - how the project evolved from cleaning to SQL, modeling, dashboarding, and portfolio packaging
- [Roadmap](ROADMAP.md) - what would turn this static case study into a stronger analytics product
- [Validation and boundaries](docs/VALIDATION.md) - what the project proves and what it does not claim
- [Product memo](memo/product_memo.md) - stakeholder-ready recommendations and limitations

## Workflow

```mermaid
flowchart LR
    A["Raw App Data"] --> B["Cleaning + Standardization"]
    C["Raw Review Data"] --> B
    B --> D["SQLite Warehouse"]
    D --> E["SQL Analysis"]
    D --> F["Python Analysis"]
    F --> G["Segmentation + Sentiment + Modeling"]
    E --> H["Dashboard Assets"]
    G --> H
    G --> I["Product Memo"]
```

## What I Built

### Data Engineering

- cleaned raw fields like `Installs`, `Size`, `Price`, and `Reviews`
- removed the corrupted source row and dropped unusable ratings
- standardized categorical fields like `Type` and `Content Rating`
- deduplicated app-level records and stored clean tables in SQLite
- generated reusable processed datasets in [`data/processed/`](data/processed)

### SQL Analysis

The SQL layer answers the core descriptive questions:

- Which categories perform best on rating and review volume?
- How does quality shift by install tier?
- How do free and paid apps compare within category?
- Which apps dominate review volume inside each category?
- How closely do app ratings align with review sentiment?

Core query files:

- [category_performance.sql](sql/category_performance.sql)
- [install_tiers.sql](sql/install_tiers.sql)
- [free_paid_rating_delta.sql](sql/free_paid_rating_delta.sql)
- [top_apps_ranked.sql](sql/top_apps_ranked.sql)
- [sentiment_join.sql](sql/sentiment_join.sql)

### Python Analysis

Python was used to go beyond descriptive SQL:

- **RFM-style segmentation:** recency, review volume, and installs
- **Sentiment analysis:** polarity distribution, category-level negatives, review text patterns
- **Recency analysis:** how update freshness relates to ratings and installs
- **Model interpretation:** a `RandomForestClassifier` predicting whether an app clears the `4.0+` rating threshold

### Decision Support Outputs

- interactive local dashboard: [dashboard/local_dashboard.html](dashboard/local_dashboard.html)
- product memo: [memo/product_memo.md](memo/product_memo.md)
- PDF memo: [memo/product_memo.pdf](memo/product_memo.pdf)
- repo preview image: [repo_preview.png](repo_preview.png)

## Dashboard + Memo

| Deliverable | Purpose |
| --- | --- |
| [Local Dashboard](dashboard/local_dashboard.html) | Interactive summary for category intelligence, sentiment, and app health |
| [Product Memo](memo/product_memo.md) | Executive summary with findings, recommendations, and limitations |
| [Dashboard Preview](repo_preview.png) | Repo-friendly static image for GitHub |

## Machine Learning, Kept Honest

The ML component is intentionally lightweight. The goal was not to build a production model. The goal was to understand which features were most associated with apps clearing a `4.0` rating threshold.

**Target**

- `1` = app rating `>= 4.0`
- `0` = app rating `< 4.0`

**Features**

- category
- installs
- reviews
- size
- type
- content rating
- average sentiment

**Reported metrics**

- Precision: **0.844**
- Recall: **0.793**
- F1: **0.818**

**Takeaways**

- review volume carried the most predictive weight
- app size and category context also mattered
- sentiment helped, but it worked best as part of the broader feature set

## Repo Tour

| Path | What You Will Find |
| --- | --- |
| [data/processed/](data/processed) | Cleaned datasets, SQL outputs, modeling summaries, and final metrics |
| [notebooks/](notebooks) | Executed notebooks for cleaning, SQL, Python analysis, and modeling |
| [sql/](sql) | Reusable SQL query files |
| [figures/](figures) | Charts used across the dashboard and memo |
| [dashboard/](dashboard) | Local HTML dashboard and preview assets |
| [memo/](memo) | Product memo in Markdown and PDF |
| [scripts/](scripts) | Rebuild pipeline and notebook generator |

## Quick Start

### 1. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 2. Add raw data

Place these files in `data/raw/`:

- `googleplaystore.csv`
- `googleplaystore_user_reviews.csv`

Dataset source: [Kaggle - Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps)

### 3. Run the full build

```bash
python3 scripts/project_pipeline.py
```

### 4. Regenerate notebooks if needed

```bash
python3 scripts/generate_notebooks.py
```

## Deliverables

- cleaned app dataset: [data/processed/apps_cleaned.csv](data/processed/apps_cleaned.csv)
- cleaned review dataset: [data/processed/reviews_cleaned.csv](data/processed/reviews_cleaned.csv)
- SQLite database: [data/processed/google_playstore.db](data/processed/google_playstore.db)
- project metrics: [data/processed/project_metrics.json](data/processed/project_metrics.json)
- executed notebooks: [notebooks/](notebooks)
- chart exports: [figures/](figures)
- memo outputs: [memo/](memo)

<details>
<summary><strong>Limitations</strong></summary>

- This is observational data, so the project highlights patterns rather than proving causality.
- Installs and reviews are proxies for engagement, not true event-level behavior.
- Review sentiment is useful, but some apps have richer review coverage than others.
- The repo ships with a polished local dashboard instead of a public Tableau link.

</details>

<details>
<summary><strong>Next Steps</strong></summary>

- add event-level retention and funnel data
- compare pre/post update behavior instead of using freshness as a proxy
- track sentiment and ratings over time instead of treating them as static summaries
- layer in monetization or revenue data for stronger business prioritization

</details>
