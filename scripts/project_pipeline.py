from __future__ import annotations

import json
import math
import sqlite3
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from wordcloud import STOPWORDS, WordCloud


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
MEMO_DIR = PROJECT_ROOT / "memo"
SQL_DIR = PROJECT_ROOT / "sql"

DB_PATH = PROCESSED_DIR / "google_playstore.db"
METRICS_PATH = PROCESSED_DIR / "project_metrics.json"
README_PATH = PROJECT_ROOT / "README.md"
MEMO_MD_PATH = MEMO_DIR / "product_memo.md"
MEMO_PDF_PATH = MEMO_DIR / "product_memo.pdf"
DASHBOARD_HTML_PATH = DASHBOARD_DIR / "local_dashboard.html"
DASHBOARD_PREVIEW_PATH = DASHBOARD_DIR / "dashboard_preview.png"
TABLEAU_LINK_PATH = DASHBOARD_DIR / "tableau_link.md"

SQL_FILES = {
    "category_performance": SQL_DIR / "category_performance.sql",
    "install_tiers": SQL_DIR / "install_tiers.sql",
    "free_paid_rating_delta": SQL_DIR / "free_paid_rating_delta.sql",
    "top_apps_ranked": SQL_DIR / "top_apps_ranked.sql",
    "sentiment_join": SQL_DIR / "sentiment_join.sql",
}


def load_dashboard_font(size: int) -> ImageFont.ImageFont:
    font_candidates = [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for candidate in font_candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def ensure_directories() -> None:
    for path in [PROCESSED_DIR, FIGURES_DIR, DASHBOARD_DIR, MEMO_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def snake_case(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def parse_size_to_mb(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return np.nan
    if text == "Varies with device":
        return np.nan
    if text.endswith("M"):
        return float(text[:-1])
    if text.endswith("k"):
        return float(text[:-1]) / 1024.0
    return pd.to_numeric(text, errors="coerce")


def normalize_type(value: Any, price: float | None) -> str | None:
    if pd.isna(value) or str(value).strip() in {"", "0", "nan", "None"}:
        if price is not None and not pd.isna(price):
            return "Paid" if price > 0 else "Free"
        return None
    raw = str(value).strip().lower()
    if raw == "free":
        return "Free"
    if raw == "paid":
        return "Paid"
    return str(value).strip().title()


def normalize_content_rating(value: Any) -> str | None:
    if pd.isna(value):
        return None
    raw = str(value).strip()
    mapping = {
        "Adults only 18+": "Adults Only 18+",
        "Everyone": "Everyone",
        "Everyone 10+": "Everyone 10+",
        "Mature 17+": "Mature 17+",
        "Teen": "Teen",
        "Unrated": "Unrated",
    }
    return mapping.get(raw, raw.title())


def install_tier(installs: float) -> str:
    if pd.isna(installs):
        return "Unknown"
    if installs >= 10_000_000:
        return "Tier 1: 10M+"
    if installs >= 1_000_000:
        return "Tier 2: 1M-10M"
    if installs >= 100_000:
        return "Tier 3: 100K-1M"
    return "Tier 4: <100K"


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    apps = pd.read_csv(RAW_DIR / "googleplaystore.csv")
    reviews = pd.read_csv(RAW_DIR / "googleplaystore_user_reviews.csv")
    return apps, reviews


def clean_apps_data(raw_apps: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    apps = raw_apps.copy()
    apps.columns = [snake_case(column) for column in apps.columns]

    rating_numeric = pd.to_numeric(apps["rating"], errors="coerce")
    corrupted_mask = rating_numeric > 5
    apps = apps.loc[~corrupted_mask].copy()

    apps["rating"] = pd.to_numeric(apps["rating"], errors="coerce")
    apps["reviews"] = pd.to_numeric(apps["reviews"], errors="coerce")
    apps["installs"] = (
        apps["installs"].astype(str).str.replace(",", "", regex=False).str.replace("+", "", regex=False)
    )
    apps["installs"] = pd.to_numeric(apps["installs"], errors="coerce")
    apps["price"] = pd.to_numeric(apps["price"].astype(str).str.replace("$", "", regex=False), errors="coerce")
    apps["size_mb"] = apps["size"].map(parse_size_to_mb)
    apps["type"] = [normalize_type(value, price) for value, price in zip(apps["type"], apps["price"])]
    apps["content_rating"] = apps["content_rating"].map(normalize_content_rating)
    apps["last_updated"] = pd.to_datetime(apps["last_updated"], errors="coerce")
    apps["category"] = apps["category"].astype(str).str.replace("_", " ").str.title()
    apps["genres"] = apps["genres"].astype(str).str.replace(";", " / ", regex=False)

    rating_nulls = int(apps["rating"].isna().sum())
    apps = apps.dropna(subset=["rating"]).copy()

    pre_dedup_rows = len(apps)
    apps = (
        apps.sort_values(["reviews", "last_updated"], ascending=[False, False])
        .drop_duplicates(subset=["app"], keep="first")
        .reset_index(drop=True)
    )
    duplicate_rows_removed = pre_dedup_rows - len(apps)

    reference_date = apps["last_updated"].max()
    apps["last_updated_days"] = (reference_date - apps["last_updated"]).dt.days
    apps["install_tier"] = apps["installs"].map(install_tier)
    apps["is_free"] = (apps["type"] == "Free").astype(int)
    apps["rating_above_4"] = (apps["rating"] >= 4.0).astype(int)

    columns = [
        "app",
        "category",
        "rating",
        "reviews",
        "size_mb",
        "installs",
        "type",
        "price",
        "content_rating",
        "genres",
        "last_updated",
        "current_ver",
        "android_ver",
        "last_updated_days",
        "install_tier",
        "is_free",
        "rating_above_4",
    ]
    apps = apps[columns].copy()

    cleaning_log = {
        "raw_app_rows": int(len(raw_apps)),
        "corrupted_rows_removed": int(corrupted_mask.sum()),
        "rows_dropped_missing_rating": rating_nulls,
        "duplicate_rows_removed": int(duplicate_rows_removed),
        "clean_app_rows": int(len(apps)),
    }
    return apps, cleaning_log


def clean_reviews_data(raw_reviews: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    reviews = raw_reviews.copy()
    reviews.columns = [snake_case(column) for column in reviews.columns]

    reviews["translated_review"] = reviews["translated_review"].replace("nan", np.nan)
    reviews["sentiment"] = reviews["sentiment"].replace("nan", np.nan)
    reviews["sentiment_polarity"] = pd.to_numeric(reviews["sentiment_polarity"], errors="coerce")
    reviews["sentiment_subjectivity"] = pd.to_numeric(reviews["sentiment_subjectivity"], errors="coerce")

    pre_dedup_rows = len(reviews)
    reviews = reviews.drop_duplicates().reset_index(drop=True)

    review_log = {
        "raw_review_rows": int(len(raw_reviews)),
        "duplicate_review_rows_removed": int(pre_dedup_rows - len(reviews)),
        "clean_review_rows": int(len(reviews)),
        "non_null_review_text_rows": int(reviews["translated_review"].notna().sum()),
    }
    return reviews, review_log


def build_review_summary(reviews: pd.DataFrame) -> pd.DataFrame:
    summary = (
        reviews.groupby("app", dropna=False)
        .agg(
            review_count=("translated_review", lambda series: int(series.notna().sum())),
            avg_sentiment=("sentiment_polarity", "mean"),
            avg_subjectivity=("sentiment_subjectivity", "mean"),
            negative_review_share=("sentiment_polarity", lambda series: float((series < 0).mean())),
            positive_review_share=("sentiment_polarity", lambda series: float((series > 0).mean())),
        )
        .reset_index()
    )
    return summary


def save_clean_data(apps: pd.DataFrame, reviews: pd.DataFrame, review_summary: pd.DataFrame) -> None:
    apps_to_save = apps.copy()
    apps_to_save["last_updated"] = apps_to_save["last_updated"].dt.strftime("%Y-%m-%d")
    apps_to_save.to_csv(PROCESSED_DIR / "apps_cleaned.csv", index=False)
    reviews.to_csv(PROCESSED_DIR / "reviews_cleaned.csv", index=False)
    review_summary.to_csv(PROCESSED_DIR / "review_summary.csv", index=False)


def build_database(apps: pd.DataFrame, reviews: pd.DataFrame, review_summary: pd.DataFrame) -> None:
    if DB_PATH.exists():
        DB_PATH.unlink()

    apps_sql = apps.copy()
    apps_sql["last_updated"] = apps_sql["last_updated"].dt.strftime("%Y-%m-%d")

    with sqlite3.connect(DB_PATH) as connection:
        apps_sql.to_sql("apps", connection, index=False, if_exists="replace")
        reviews.to_sql("reviews", connection, index=False, if_exists="replace")
        review_summary.to_sql("review_summary", connection, index=False, if_exists="replace")


def run_sql_queries() -> dict[str, pd.DataFrame]:
    outputs: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(DB_PATH) as connection:
        for name, sql_path in SQL_FILES.items():
            query = sql_path.read_text()
            dataframe = pd.read_sql_query(query, connection)
            outputs[name] = dataframe
            dataframe.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
    return outputs


def prepare_analysis_frame(apps: pd.DataFrame, review_summary: pd.DataFrame) -> pd.DataFrame:
    analysis = apps.merge(review_summary, on="app", how="left")
    return analysis


def compute_rfm_segments(analysis: pd.DataFrame) -> pd.DataFrame:
    frame = analysis.copy()
    frame["recency_score"] = pd.qcut(
        frame["last_updated_days"].rank(method="first"), 4, labels=[4, 3, 2, 1]
    ).astype(int)
    frame["frequency_score"] = pd.qcut(
        frame["reviews"].rank(method="first"), 4, labels=[1, 2, 3, 4]
    ).astype(int)
    frame["monetary_score"] = pd.qcut(
        frame["installs"].rank(method="first"), 4, labels=[1, 2, 3, 4]
    ).astype(int)
    frame["rfm_score"] = (
        frame["recency_score"] + frame["frequency_score"] + frame["monetary_score"]
    )

    segment_conditions = [
        (frame["recency_score"] >= 3) & (frame["frequency_score"] >= 3) & (frame["monetary_score"] >= 3),
        (frame["recency_score"] <= 2) & (frame["frequency_score"] >= 3) & (frame["monetary_score"] >= 3),
        (frame["recency_score"] >= 3) & (frame["frequency_score"] <= 2) & (frame["monetary_score"] <= 2),
    ]
    segment_labels = ["Star Apps", "Declining Apps", "Hidden Gems"]
    frame["segment"] = np.select(segment_conditions, segment_labels, default="Low Priority")
    return frame


def save_dataframe_preview(dataframe: pd.DataFrame, path: Path, rows: int = 10) -> None:
    dataframe.head(rows).to_csv(path, index=False)


def format_millions(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"


def plot_category_ratings(apps: pd.DataFrame, category_performance: pd.DataFrame) -> None:
    category_installs = apps.groupby("category", as_index=False)["installs"].mean()
    category_installs["install_tier"] = category_installs["installs"].map(install_tier)
    plot_df = category_performance.merge(category_installs[["category", "install_tier"]], on="category", how="left")
    plot_df = plot_df.sort_values("avg_rating", ascending=True)

    palette = {
        "Tier 1: 10M+": "#0f766e",
        "Tier 2: 1M-10M": "#f59e0b",
        "Tier 3: 100K-1M": "#2563eb",
        "Tier 4: <100K": "#64748b",
    }

    plt.figure(figsize=(12, 10))
    plt.barh(
        plot_df["category"],
        plot_df["avg_rating"],
        color=[palette.get(value, "#94a3b8") for value in plot_df["install_tier"]],
    )
    plt.xlabel("Average rating")
    plt.ylabel("Category")
    plt.title("Average rating by category, colored by average install tier")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "category_ratings.png", dpi=220, bbox_inches="tight")
    plt.close()


def plot_category_intelligence(analysis: pd.DataFrame) -> pd.DataFrame:
    top_apps = (
        analysis.sort_values(["category", "installs", "rating"], ascending=[True, False, False])
        .drop_duplicates("category")
        .loc[:, ["category", "app"]]
        .rename(columns={"app": "top_app"})
    )
    category_summary = (
        analysis.groupby("category", as_index=False)
        .agg(
            avg_rating=("rating", "mean"),
            avg_installs=("installs", "mean"),
            app_count=("app", "count"),
            avg_sentiment=("avg_sentiment", "mean"),
        )
        .merge(top_apps, on="category", how="left")
    )
    category_summary["avg_installs"] = category_summary["avg_installs"].fillna(0)

    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        category_summary["avg_installs"],
        category_summary["avg_rating"],
        s=category_summary["app_count"] * 12,
        c=category_summary["avg_rating"],
        cmap="viridis",
        alpha=0.75,
        edgecolors="white",
        linewidths=0.8,
    )
    plt.xscale("log")
    plt.xlabel("Average installs (log scale)")
    plt.ylabel("Average rating")
    plt.title("Category intelligence: rating, installs, and category depth")
    plt.colorbar(scatter, label="Average rating")

    label_df = category_summary.nlargest(8, "avg_installs")
    for _, row in label_df.iterrows():
        plt.annotate(row["category"], (row["avg_installs"], row["avg_rating"]), fontsize=8, alpha=0.9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "category_intelligence.png", dpi=220, bbox_inches="tight")
    plt.close()
    return category_summary


def plot_sentiment_outputs(analysis: pd.DataFrame, reviews: pd.DataFrame) -> dict[str, pd.DataFrame]:
    review_with_type = reviews.merge(analysis[["app", "type", "category"]], on="app", how="left")
    review_with_type = review_with_type.dropna(subset=["sentiment_polarity"])

    plt.figure(figsize=(10, 6))
    sns.histplot(review_with_type["sentiment_polarity"], bins=40, color="#0f766e", kde=True)
    plt.title("Sentiment polarity distribution across all reviews")
    plt.xlabel("Sentiment polarity")
    plt.ylabel("Review count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sentiment_distribution.png", dpi=220, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.boxplot(
        data=review_with_type,
        x="type",
        y="sentiment_polarity",
        hue="type",
        palette={"Free": "#2563eb", "Paid": "#f59e0b"},
        legend=False,
    )
    plt.title("Free vs paid sentiment polarity")
    plt.xlabel("App type")
    plt.ylabel("Sentiment polarity")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "free_vs_paid_sentiment.png", dpi=220, bbox_inches="tight")
    plt.close()

    negative_categories = (
        review_with_type.groupby("category", as_index=False)
        .agg(avg_sentiment=("sentiment_polarity", "mean"), review_count=("translated_review", "count"))
        .sort_values("avg_sentiment", ascending=True)
        .head(10)
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=negative_categories,
        x="avg_sentiment",
        y="category",
        hue="category",
        palette="rocket",
        legend=False,
    )
    plt.title("Top 10 categories with the most negative average sentiment")
    plt.xlabel("Average sentiment polarity")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "negative_categories.png", dpi=220, bbox_inches="tight")
    plt.close()

    sentiment_scatter = analysis.loc[analysis["review_count"] >= 10, ["app", "category", "rating", "avg_sentiment"]].dropna()
    correlation = sentiment_scatter["rating"].corr(sentiment_scatter["avg_sentiment"])

    plt.figure(figsize=(10, 6))
    sns.regplot(
        data=sentiment_scatter,
        x="avg_sentiment",
        y="rating",
        scatter_kws={"alpha": 0.35, "s": 28},
        line_kws={"color": "#dc2626"},
    )
    plt.title("App rating vs average review sentiment")
    plt.xlabel("Average sentiment polarity")
    plt.ylabel("App rating")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "sentiment_vs_rating.png", dpi=220, bbox_inches="tight")
    plt.close()

    negative_text = " ".join(
        review_with_type.loc[review_with_type["sentiment_polarity"] < -0.3, "translated_review"].dropna().astype(str)
    )
    wordcloud = WordCloud(
        width=1200,
        height=700,
        background_color="white",
        stopwords=STOPWORDS,
        collocations=False,
        max_words=120,
        colormap="magma",
    ).generate(negative_text)
    plt.figure(figsize=(12, 7))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")
    plt.title("Word cloud of negative reviews")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "negative_wordcloud.png", dpi=220, bbox_inches="tight")
    plt.close()

    negative_categories.to_csv(PROCESSED_DIR / "negative_categories.csv", index=False)
    sentiment_scatter.to_csv(PROCESSED_DIR / "sentiment_scatter.csv", index=False)

    return {
        "negative_categories": negative_categories,
        "sentiment_scatter": sentiment_scatter,
        "sentiment_correlation": pd.DataFrame({"correlation": [correlation]}),
    }


def plot_rfm_outputs(segmented: pd.DataFrame) -> pd.DataFrame:
    heatmap_data = (
        segmented.pivot_table(index="category", columns="segment", values="app", aggfunc="count", fill_value=0)
        .reindex(columns=["Star Apps", "Declining Apps", "Hidden Gems", "Low Priority"])
        .sort_values("Star Apps", ascending=False)
    )

    plt.figure(figsize=(12, 10))
    sns.heatmap(heatmap_data, cmap="YlGnBu", linewidths=0.3, linecolor="white")
    plt.title("RFM-style app segment distribution by category")
    plt.xlabel("Segment")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "rfm_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close()

    top_apps_per_segment = (
        segmented.sort_values(["segment", "rating", "installs", "reviews"], ascending=[True, False, False, False])
        .groupby("segment")
        .head(5)
        .loc[:, ["segment", "app", "category", "rating", "installs", "last_updated"]]
        .copy()
    )
    top_apps_per_segment["last_updated"] = top_apps_per_segment["last_updated"].dt.strftime("%Y-%m-%d")
    top_apps_per_segment.to_csv(PROCESSED_DIR / "top_apps_per_segment.csv", index=False)

    return heatmap_data


def plot_update_recency(analysis: pd.DataFrame) -> pd.DataFrame:
    recency = analysis.copy()
    bins = [-1, 90, 365, 730, np.inf]
    labels = ["Last 3 months", "3-12 months", "1-2 years", "2+ years"]
    recency["update_bucket"] = pd.cut(recency["last_updated_days"], bins=bins, labels=labels)

    summary = (
        recency.groupby("update_bucket", as_index=False, observed=False)
        .agg(avg_rating=("rating", "mean"), avg_installs=("installs", "mean"), app_count=("app", "count"))
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(
        data=summary,
        x="update_bucket",
        y="avg_rating",
        hue="update_bucket",
        palette="crest",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Average rating by update recency")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Average rating")
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=summary,
        x="update_bucket",
        y="avg_installs",
        hue="update_bucket",
        palette="flare",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Average installs by update recency")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Average installs")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: format_millions(value)))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "update_recency.png", dpi=220, bbox_inches="tight")
    plt.close()

    summary.to_csv(PROCESSED_DIR / "update_recency_summary.csv", index=False)
    return summary


def train_rating_model(analysis: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, Pipeline]:
    model_frame = analysis.copy()
    model_frame["avg_sentiment"] = model_frame["avg_sentiment"].fillna(model_frame["avg_sentiment"].median())
    model_frame["content_rating"] = model_frame["content_rating"].fillna("Unknown")
    model_frame["type"] = model_frame["type"].fillna("Unknown")

    feature_columns = [
        "category",
        "installs",
        "reviews",
        "size_mb",
        "type",
        "content_rating",
        "avg_sentiment",
    ]
    target = model_frame["rating_above_4"]
    features = model_frame[feature_columns]

    numeric_features = ["installs", "reviews", "size_mb", "avg_sentiment"]
    categorical_features = ["category", "type", "content_rating"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]), numeric_features),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=350,
        random_state=42,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    metrics = {
        "precision": precision_score(y_test, predictions),
        "recall": recall_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "accuracy": accuracy_score(y_test, predictions),
    }

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    importance_frame = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
        "importance", ascending=False
    )
    importance_frame.to_csv(PROCESSED_DIR / "model_feature_importance.csv", index=False)

    top_plot = importance_frame.head(12).sort_values("importance", ascending=True)
    plt.figure(figsize=(10, 6))
    plt.barh(top_plot["feature"], top_plot["importance"], color="#2563eb")
    plt.title("Top model feature importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_feature_importance.png", dpi=220, bbox_inches="tight")
    plt.close()

    return metrics, importance_frame, pipeline


def summarize_feature_groups(importance_frame: pd.DataFrame) -> dict[str, float]:
    groups = {
        "category": 0.0,
        "installs": 0.0,
        "reviews": 0.0,
        "size_mb": 0.0,
        "type": 0.0,
        "content_rating": 0.0,
        "avg_sentiment": 0.0,
    }

    for _, row in importance_frame.iterrows():
        feature = row["feature"]
        importance = float(row["importance"])
        if feature.startswith("numeric__installs"):
            groups["installs"] += importance
        elif feature.startswith("numeric__reviews"):
            groups["reviews"] += importance
        elif feature.startswith("numeric__size_mb"):
            groups["size_mb"] += importance
        elif feature.startswith("numeric__avg_sentiment"):
            groups["avg_sentiment"] += importance
        elif feature.startswith("categorical__category_"):
            groups["category"] += importance
        elif feature.startswith("categorical__type_"):
            groups["type"] += importance
        elif feature.startswith("categorical__content_rating_"):
            groups["content_rating"] += importance
    return groups


def build_dashboard_preview(metrics: dict[str, Any]) -> None:
    images = {
        "category": Image.open(FIGURES_DIR / "category_ratings.png"),
        "category_intelligence": Image.open(FIGURES_DIR / "category_intelligence.png"),
        "sentiment": Image.open(FIGURES_DIR / "negative_categories.png"),
        "rfm": Image.open(FIGURES_DIR / "rfm_heatmap.png"),
    }

    canvas = Image.new("RGB", (1800, 1800), color=(248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    title_font = load_dashboard_font(34)
    body_font = load_dashboard_font(22)

    draw.rectangle((0, 0, 1800, 180), fill=(15, 23, 42))
    draw.text((50, 32), "Google Play Store Product Analytics Dashboard", fill="white", font=title_font)
    draw.text(
        (50, 92),
        f"Avg rating {metrics['executive']['avg_rating']:.2f} | Apps {metrics['executive']['total_apps']:,} | Categories {metrics['executive']['total_categories']}",
        fill=(191, 219, 254),
        font=body_font,
    )
    draw.text(
        (50, 124),
        f"Free apps {metrics['executive']['pct_free_apps']:.1f}% | Sentiment-rating correlation {metrics['sentiment']['correlation']:.2f}",
        fill=(191, 219, 254),
        font=body_font,
    )

    slots = {
        "category": (50, 220, 850, 900),
        "category_intelligence": (930, 220, 1730, 900),
        "sentiment": (50, 960, 850, 1640),
        "rfm": (930, 960, 1730, 1640),
    }

    for name, box in slots.items():
        image = images[name].copy()
        image.thumbnail((box[2] - box[0], box[3] - box[1]))
        canvas.paste(image, (box[0], box[1]))

    canvas.save(DASHBOARD_PREVIEW_PATH)


def dataframe_to_html_table(dataframe: pd.DataFrame, classes: str = "table") -> str:
    return dataframe.to_html(index=False, classes=classes, border=0)


def write_dashboard_html(
    metrics: dict[str, Any],
    category_summary: pd.DataFrame,
    negative_categories: pd.DataFrame,
    top_apps_per_segment: pd.DataFrame,
    divergence_table: pd.DataFrame,
) -> None:
    top_segment_table = top_apps_per_segment.copy()
    top_segment_table["installs"] = top_segment_table["installs"].map(lambda value: f"{int(value):,}")

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Google Play Store Product Analytics Dashboard</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    :root {{
      --bg: #f8fafc;
      --ink: #0f172a;
      --muted: #475569;
      --card: #ffffff;
      --accent: #0f766e;
      --accent-2: #2563eb;
      --border: #dbe2ea;
    }}
    body {{
      margin: 0;
      font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
      background: linear-gradient(160deg, #eff6ff 0%, #f8fafc 45%, #fefce8 100%);
      color: var(--ink);
    }}
    .wrap {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 32px 20px 60px;
    }}
    .hero {{
      background: rgba(255, 255, 255, 0.88);
      border: 1px solid var(--border);
      border-radius: 24px;
      padding: 28px;
      backdrop-filter: blur(10px);
      box-shadow: 0 24px 80px rgba(15, 23, 42, 0.08);
    }}
    .hero h1 {{
      margin: 0 0 12px;
      font-size: 32px;
    }}
    .hero p {{
      margin: 0;
      color: var(--muted);
      line-height: 1.6;
      max-width: 820px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin: 20px 0 32px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 12px 40px rgba(15, 23, 42, 0.05);
    }}
    .kpi {{
      font-size: 28px;
      font-weight: 700;
      margin-top: 10px;
    }}
    .section {{
      margin-top: 28px;
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 20px;
      align-items: start;
    }}
    .section.single {{
      grid-template-columns: 1fr;
    }}
    .caption {{
      color: var(--muted);
      font-size: 14px;
      line-height: 1.6;
      margin: 8px 0 18px;
    }}
    img {{
      width: 100%;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: white;
    }}
    h2 {{
      margin: 0 0 8px;
      font-size: 24px;
    }}
    h3 {{
      margin: 0 0 10px;
      font-size: 18px;
    }}
    .table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    .table th, .table td {{
      border-bottom: 1px solid var(--border);
      text-align: left;
      padding: 10px 8px;
    }}
    .table th {{
      color: var(--muted);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      font-size: 12px;
    }}
    @media (max-width: 900px) {{
      .section {{
        grid-template-columns: 1fr;
      }}
      .hero h1 {{
        font-size: 26px;
      }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>Google Play Store Product Analytics</h1>
      <p>A local dashboard preview built from the cleaned Google Play Store dataset. The views mirror the Tableau brief: executive summary, category intelligence, sentiment and reviews, and app health segmentation.</p>
      <div class="grid">
        <div class="card">
          <div>Average rating</div>
          <div class="kpi">{metrics['executive']['avg_rating']:.2f}</div>
        </div>
        <div class="card">
          <div>Total apps</div>
          <div class="kpi">{metrics['executive']['total_apps']:,}</div>
        </div>
        <div class="card">
          <div>Total categories</div>
          <div class="kpi">{metrics['executive']['total_categories']}</div>
        </div>
        <div class="card">
          <div>Free apps</div>
          <div class="kpi">{metrics['executive']['pct_free_apps']:.1f}%</div>
        </div>
      </div>
    </section>

    <section class="section">
      <div class="card">
        <h2>View 1 - Executive Summary</h2>
        <p class="caption">Insight: categories with stronger ratings are not always the ones with the biggest install footprints, which is why install tier is shown alongside rating.</p>
        <img src="../figures/category_ratings.png" alt="Average rating by category">
      </div>
      <div class="card">
        <h3>Top categories by average rating</h3>
        {dataframe_to_html_table(category_summary.sort_values('avg_rating', ascending=False).head(10)[['category', 'avg_rating', 'app_count', 'avg_sentiment']].round(3))}
      </div>
    </section>

    <section class="section">
      <div class="card">
        <h2>View 2 - Category Intelligence</h2>
        <p class="caption">Insight: a small group of categories combines scale and healthy ratings, but several large categories sit closer to the platform average than their install counts suggest.</p>
        <img src="../figures/category_intelligence.png" alt="Category intelligence scatter plot">
      </div>
      <div class="card">
        <h3>Highest-install categories</h3>
        {dataframe_to_html_table(category_summary.sort_values('avg_installs', ascending=False).head(10)[['category', 'avg_rating', 'avg_installs', 'app_count', 'top_app']].assign(avg_installs=lambda df: df['avg_installs'].round(0).map(lambda value: f"{int(value):,}")))}
      </div>
    </section>

    <section class="section">
      <div class="card">
        <h2>View 3 - Sentiment and Reviews</h2>
        <p class="caption">Insight: review language and star ratings move together, but not perfectly. Categories with the biggest divergence deserve qualitative review before product decisions are made.</p>
        <img src="../figures/negative_categories.png" alt="Negative sentiment categories">
        <div style="height: 16px;"></div>
        <img src="../figures/free_vs_paid_sentiment.png" alt="Free vs paid sentiment">
      </div>
      <div class="card">
        <h3>Most negative categories</h3>
        {dataframe_to_html_table(negative_categories.round(3))}
        <h3 style="margin-top: 22px;">Largest rating-sentiment divergence</h3>
        {dataframe_to_html_table(divergence_table.round(3))}
      </div>
    </section>

    <section class="section">
      <div class="card">
        <h2>View 4 - App Health Segmentation</h2>
        <p class="caption">Insight: the healthiest portfolio clusters among recently updated, high-volume apps, while a meaningful share of high-scale apps look like they are coasting on legacy demand.</p>
        <img src="../figures/rfm_heatmap.png" alt="RFM segment heatmap">
      </div>
      <div class="card">
        <h3>Top apps per segment</h3>
        {dataframe_to_html_table(top_segment_table)}
      </div>
    </section>
  </div>
</body>
</html>
"""
    DASHBOARD_HTML_PATH.write_text(html, encoding="utf-8")


def build_divergence_table(analysis: pd.DataFrame) -> pd.DataFrame:
    category_divergence = (
        analysis.dropna(subset=["avg_sentiment"])
        .groupby("category", as_index=False)
        .agg(avg_rating=("rating", "mean"), avg_sentiment=("avg_sentiment", "mean"))
    )
    category_divergence["rating_z"] = (
        (category_divergence["avg_rating"] - category_divergence["avg_rating"].mean())
        / category_divergence["avg_rating"].std(ddof=0)
    )
    category_divergence["sentiment_z"] = (
        (category_divergence["avg_sentiment"] - category_divergence["avg_sentiment"].mean())
        / category_divergence["avg_sentiment"].std(ddof=0)
    )
    category_divergence["divergence"] = (category_divergence["rating_z"] - category_divergence["sentiment_z"]).abs()
    divergence_table = category_divergence.sort_values("divergence", ascending=False).head(10)
    divergence_table.to_csv(PROCESSED_DIR / "rating_sentiment_divergence.csv", index=False)
    return divergence_table


def build_model_takeaways(group_importance: dict[str, float]) -> list[str]:
    ranked = sorted(group_importance.items(), key=lambda item: item[1], reverse=True)
    first, second, third = ranked[:3]
    templates = {
        "avg_sentiment": "Average sentiment carried the most predictive weight, which suggests review tone captures user-perceived quality beyond star ratings alone.",
        "reviews": "Review volume mattered, indicating that engagement and social proof remain strong signals of whether an app clears the 4.0 rating bar.",
        "installs": "Install scale mattered, but it was not the single best signal, which means sheer reach is not enough to explain strong quality perception.",
        "size_mb": "App size contributed meaningfully, which hints that release complexity and user expectations around heavier apps show up in the rating outcome.",
        "category": "Category mix explained a large share of the model, pointing to structural differences in how users rate app types.",
        "type": "Free versus paid positioning influenced the model, although it was weaker than product quality signals.",
        "content_rating": "Content rating mattered, suggesting audience context changes how forgiving users are when they rate apps.",
    }
    return [templates[key] for key, _ in [first, second, third]]


def write_memo_markdown(metrics: dict[str, Any]) -> None:
    findings = metrics["memo"]["findings"]
    recommendations = metrics["memo"]["recommendations"]
    markdown = f"""# Product Memo

TO: VP of Product  
FROM: Data Analyst  
DATE: 2026-04-21  
RE: Google Play Store - App Quality and Retention Signals Analysis

## Situation
I analyzed Google Play Store app metadata and user reviews to understand what most strongly shapes app quality perception. The goal was to identify where portfolio decisions on updates, category focus, and review monitoring could improve rating health at scale.

## Findings
- {findings[0]}
- {findings[1]}
- {findings[2]}
- {findings[3]}

## Recommendations
- {recommendations[0]}
- {recommendations[1]}
- {recommendations[2]}

## Limitations
This dataset captures app attributes and review language, but it does not include event-level usage data such as sessions, retention, churn, or feature adoption. That means installs and review counts act as engagement proxies rather than direct behavioral evidence, and we cannot separate user acquisition effects from product quality effects.

## Next Steps
With two more weeks and access to session data, I would build retention cohorts by category and install tier, isolate the onboarding and feature funnels for low-sentiment apps, and measure whether update cadence changes lead to better downstream retention or only short-term rating lifts.
"""
    MEMO_MD_PATH.write_text(markdown, encoding="utf-8")


def write_memo_pdf(metrics: dict[str, Any]) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="MemoBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="MemoHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=6,
            spaceBefore=8,
        )
    )

    doc = SimpleDocTemplate(
        str(MEMO_PDF_PATH),
        pagesize=letter,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
    )
    story: list[Any] = []

    story.append(Paragraph("Google Play Store - App Quality and Retention Signals Analysis", styles["Title"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("TO: VP of Product<br/>FROM: Data Analyst<br/>DATE: April 21, 2026", styles["MemoBody"]))

    story.append(Paragraph("Situation", styles["MemoHeading"]))
    story.append(
        Paragraph(
            "I analyzed Google Play Store app metadata and user reviews to understand what most strongly shapes app quality perception. The goal was to identify where portfolio decisions on updates, category focus, and review monitoring could improve rating health at scale.",
            styles["MemoBody"],
        )
    )

    story.append(Paragraph("Findings", styles["MemoHeading"]))
    story.append(
        ListFlowable(
            [ListItem(Paragraph(item, styles["MemoBody"])) for item in metrics["memo"]["findings"]],
            bulletType="bullet",
            start="circle",
            leftIndent=16,
        )
    )

    story.append(Paragraph("Recommendations", styles["MemoHeading"]))
    story.append(
        ListFlowable(
            [ListItem(Paragraph(item, styles["MemoBody"])) for item in metrics["memo"]["recommendations"]],
            bulletType="bullet",
            start="circle",
            leftIndent=16,
        )
    )

    story.append(Paragraph("Limitations", styles["MemoHeading"]))
    story.append(
        Paragraph(
            "This dataset captures app attributes and review language, but it does not include event-level usage data such as sessions, retention, churn, or feature adoption. Installs and review counts act as engagement proxies rather than direct behavioral evidence, so the analysis cannot isolate acquisition effects from product quality effects.",
            styles["MemoBody"],
        )
    )

    story.append(Paragraph("Next Steps", styles["MemoHeading"]))
    story.append(
        Paragraph(
            "With two more weeks and access to session data, I would build retention cohorts by category and install tier, measure onboarding and feature-funnel drop-off for low-sentiment apps, and test whether update cadence changes lead to better downstream retention rather than only short-term rating lifts.",
            styles["MemoBody"],
        )
    )

    doc.build(story)


def write_tableau_link() -> None:
    content = """# Dashboard Link

Tableau Public publication requires an authenticated browser session, so this repo includes a local interactive dashboard preview instead of a published public URL.

- Open `dashboard/local_dashboard.html` for the interactive local version.
- Use `data/processed/apps_cleaned.csv`, `data/processed/review_summary.csv`, and the CSVs in `data/processed/` as the Tableau-ready source tables.
- Use `dashboard/dashboard_preview.png` as the README screenshot.
"""
    TABLEAU_LINK_PATH.write_text(content, encoding="utf-8")


def write_data_readme() -> None:
    content = """# Data

The raw CSV files come from the Kaggle Google Play Store Apps dataset:
https://www.kaggle.com/datasets/lava18/google-play-store-apps

Raw source files are intentionally ignored in version control.

Generated local artifacts:
- `processed/apps_cleaned.csv`
- `processed/reviews_cleaned.csv`
- `processed/review_summary.csv`
- `processed/google_playstore.db`
"""
    (PROJECT_ROOT / "data" / "README.md").write_text(content, encoding="utf-8")


def write_readme(metrics: dict[str, Any], model_takeaways: list[str]) -> None:
    findings = metrics["memo"]["findings"]
    content = f"""# Google Play Store Product Analytics

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![SQL](https://img.shields.io/badge/SQL-SQLite-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Dashboard](https://img.shields.io/badge/Dashboard-Local%20HTML-0f766e)](dashboard/local_dashboard.html)

An end-to-end product analytics project that cleans messy Google Play Store data, runs production-style SQL, analyzes review sentiment, models app quality perception, and packages the results into a PM-friendly dashboard and memo.

## Business Question

What actually drives app quality perception in the Google Play Store, and where are the biggest gaps between visible ratings, review sentiment, and app maintenance signals?

## Key Findings

- {findings[0]}
- {findings[1]}
- {findings[2]}

## Dashboard

- Local interactive dashboard: [dashboard/local_dashboard.html](dashboard/local_dashboard.html)
- Dashboard notes: [dashboard/tableau_link.md](dashboard/tableau_link.md)

![Dashboard Preview](dashboard/dashboard_preview.png)

## Tech Stack

- Python: pandas, seaborn, scikit-learn, wordcloud, reportlab
- SQL: SQLite with reusable query files in [`sql/`](sql)
- Dashboarding: local HTML dashboard preview built from export-ready summary tables

## Repo Structure

```text
google-playstore-product-analytics/
|- README.md
|- data/
|- notebooks/
|- sql/
|- dashboard/
|- memo/
|- figures/
|- scripts/
`- requirements.txt
```

## Reproduce

1. Clone the repo.
2. Install dependencies: `python3 -m pip install -r requirements.txt`
3. Add the two raw CSVs to `data/raw/` if they are not already present.
4. Run the full build: `python3 scripts/project_pipeline.py`
5. Execute notebooks in order if you want the notebook deliverables refreshed:
   - `01_data_cleaning.ipynb`
   - `02_sql_analysis.ipynb`
   - `03_python_analysis.ipynb`
   - `04_modeling.ipynb`

## Deliverables

- Cleaned datasets and SQLite database in `data/processed/`
- Five production-style SQL queries in `sql/`
- Local dashboard preview and screenshot in `dashboard/`
- Product memo in `memo/product_memo.md` and `memo/product_memo.pdf`
- Modeling output and figures in `figures/`

## Model Takeaways

- {model_takeaways[0]}
- {model_takeaways[1]}
- {model_takeaways[2]}
"""
    README_PATH.write_text(content, encoding="utf-8")


def compute_metrics_payload(
    analysis: pd.DataFrame,
    category_summary: pd.DataFrame,
    sentiment_outputs: dict[str, pd.DataFrame],
    update_summary: pd.DataFrame,
    install_tier_summary: pd.DataFrame,
    divergence_table: pd.DataFrame,
    model_metrics: dict[str, float],
    group_importance: dict[str, float],
    segmented: pd.DataFrame,
) -> dict[str, Any]:
    executive = {
        "avg_rating": float(analysis["rating"].mean()),
        "total_apps": int(analysis["app"].nunique()),
        "total_categories": int(analysis["category"].nunique()),
        "pct_free_apps": float((analysis["type"] == "Free").mean() * 100),
    }

    recent_bucket = update_summary.loc[update_summary["update_bucket"] == "Last 3 months"].iloc[0]
    stale_bucket = update_summary.loc[update_summary["update_bucket"] == "2+ years"].iloc[0]
    rating_gap = float(recent_bucket["avg_rating"] - stale_bucket["avg_rating"])
    largest_tier = install_tier_summary.loc[install_tier_summary["install_tier"] == "Tier 1: 10M+"].iloc[0]
    smallest_tier = install_tier_summary.loc[install_tier_summary["install_tier"] == "Tier 4: <100K"].iloc[0]
    install_tier_rating_gap = float(largest_tier["avg_rating"] - smallest_tier["avg_rating"])

    sentiment_corr = float(sentiment_outputs["sentiment_correlation"]["correlation"].iloc[0])
    divergence_leader = divergence_table.iloc[0]
    star_share = float((segmented["segment"] == "Star Apps").mean() * 100)
    declining_share = float((segmented["segment"] == "Declining Apps").mean() * 100)

    highest_scale_category = category_summary.sort_values("avg_installs", ascending=False).iloc[0]
    top_group_drivers = sorted(group_importance.items(), key=lambda item: item[1], reverse=True)

    findings = [
        f"Apps updated within the last 3 months average {recent_bucket['avg_rating']:.2f} stars, versus {stale_bucket['avg_rating']:.2f} for apps untouched for 2 or more years, a {rating_gap:.2f}-point gap.",
        f"Apps in the 10M+ install tier average {largest_tier['avg_rating']:.2f} stars versus {smallest_tier['avg_rating']:.2f} for apps below 100K installs, a {install_tier_rating_gap:.2f}-point gap in favor of the largest products.",
        f"{divergence_leader['category']} shows the biggest rating-sentiment mismatch: {divergence_leader['avg_rating']:.2f} average rating but only {divergence_leader['avg_sentiment']:.3f} average sentiment.",
        f"Only {star_share:.1f}% of apps land in the Star Apps segment, while {declining_share:.1f}% sit in the Declining Apps bucket, suggesting a meaningful share of scale is tied to aging products.",
    ]
    recommendations = [
        f"Prioritize update cadence for stale apps with real scale: recently updated apps hold a {rating_gap:.2f}-point rating advantage over apps that have been idle for 2 or more years.",
        f"Use review text as a standing product health signal in {divergence_leader['category']} and other mismatch categories, because written feedback is deteriorating before ratings visibly collapse.",
        f"Audit high-scale portfolios such as {highest_scale_category['category']} for Declining Apps and apply the operating habits from Tier 1 products that are sustaining both reach and quality.",
    ]

    payload = {
        "executive": executive,
        "sentiment": {
            "correlation": sentiment_corr,
            "most_negative_category": sentiment_outputs["negative_categories"].iloc[0]["category"],
            "most_negative_sentiment": float(sentiment_outputs["negative_categories"].iloc[0]["avg_sentiment"]),
            "largest_divergence_category": divergence_leader["category"],
        },
        "model": {
            **{key: float(value) for key, value in model_metrics.items()},
            "top_driver_groups": top_group_drivers,
        },
        "segments": {
            "star_share": star_share,
            "declining_share": declining_share,
        },
        "memo": {
            "findings": findings,
            "recommendations": recommendations,
        },
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid", context="talk")

    raw_apps, raw_reviews = load_raw_data()
    apps, app_log = clean_apps_data(raw_apps)
    reviews, review_log = clean_reviews_data(raw_reviews)
    review_summary = build_review_summary(reviews)

    save_clean_data(apps, reviews, review_summary)
    build_database(apps, reviews, review_summary)
    sql_outputs = run_sql_queries()

    analysis = prepare_analysis_frame(apps, review_summary)
    segmented = compute_rfm_segments(analysis)
    segmented.to_csv(PROCESSED_DIR / "apps_segmented.csv", index=False)

    plot_category_ratings(apps, sql_outputs["category_performance"])
    category_summary = plot_category_intelligence(analysis)
    sentiment_outputs = plot_sentiment_outputs(analysis, reviews)
    plot_rfm_outputs(segmented)
    update_summary = plot_update_recency(analysis)
    model_metrics, importance_frame, _ = train_rating_model(analysis)
    group_importance = summarize_feature_groups(importance_frame)
    model_takeaways = build_model_takeaways(group_importance)

    divergence_table = build_divergence_table(analysis)
    top_apps_per_segment = pd.read_csv(PROCESSED_DIR / "top_apps_per_segment.csv")

    metrics = compute_metrics_payload(
        analysis=analysis,
        category_summary=category_summary,
        sentiment_outputs=sentiment_outputs,
        update_summary=update_summary,
        install_tier_summary=sql_outputs["install_tiers"],
        divergence_table=divergence_table,
        model_metrics=model_metrics,
        group_importance=group_importance,
        segmented=segmented,
    )

    write_dashboard_html(
        metrics=metrics,
        category_summary=category_summary,
        negative_categories=sentiment_outputs["negative_categories"],
        top_apps_per_segment=top_apps_per_segment,
        divergence_table=divergence_table,
    )
    build_dashboard_preview(metrics)
    write_tableau_link()
    write_data_readme()
    write_memo_markdown(metrics)
    write_memo_pdf(metrics)
    write_readme(metrics, model_takeaways)

    run_log = {
        "app_cleaning": app_log,
        "review_cleaning": review_log,
        "model_metrics": model_metrics,
        "model_driver_groups": group_importance,
    }
    (PROCESSED_DIR / "run_log.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
