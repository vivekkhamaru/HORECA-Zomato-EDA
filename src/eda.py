"""
Zomato Dataset — Exploratory Data Analysis
------------------------------------------
Run from the repository root:
    python src/eda.py
    python src/eda.py --input "path/to/file.csv" --output outputs

The source dataset is read-only. Tables and figures are written to the output folder.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Allows saving plots in headless environments.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", palette="deep")
warnings.filterwarnings("ignore", category=FutureWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EDA on the Zomato CSV dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data") / "Zomato Dataset.csv",
        help="Path to the input CSV (default: data/Zomato Dataset.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Directory in which tables and figures will be saved.",
    )
    return parser.parse_args()


def save_table(data: pd.DataFrame, path: Path, index: bool = True) -> None:
    """Save a DataFrame as CSV, creating parent directories when needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=index)


def save_figure(path: Path) -> None:
    """Save and close the current matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def top_category_plot(
    df: pd.DataFrame,
    column: str,
    output_path: Path,
    title: str,
    top_n: int = 15,
) -> None:
    if column not in df.columns:
        return
    counts = df[column].fillna("Missing").astype(str).value_counts().head(top_n)
    if counts.empty:
        return
    plt.figure(figsize=(11, 6))
    sns.barplot(x=counts.values, y=counts.index, color="#4C72B0")
    plt.xlabel("Number of records")
    plt.ylabel(column.replace("_", " "))
    plt.title(title)
    save_figure(output_path)


def numeric_distribution_plots(
    df: pd.DataFrame, numeric_columns: list[str], figures_dir: Path
) -> None:
    for column in numeric_columns:
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if values.empty or values.nunique() <= 1:
            continue
        # Histograms are more readable than attempting to plot every numeric field together.
        plt.figure(figsize=(9, 5))
        sns.histplot(values, kde=values.nunique() > 2, bins=30, color="#4C72B0")
        plt.title(f"Distribution of {column.replace('_', ' ')}")
        plt.xlabel(column.replace("_", " "))
        plt.ylabel("Frequency")
        save_figure(figures_dir / f"distribution_{column.lower()}.png")


def grouped_summary(
    df: pd.DataFrame,
    group_column: str,
    value_columns: list[str],
    output_path: Path,
    top_n: int = 20,
) -> None:
    available_values = [c for c in value_columns if c in df.columns]
    if group_column not in df.columns or not available_values:
        return
    summary = (
        df.groupby(group_column, dropna=False)[available_values]
        .agg(["count", "mean", "median"])
    )
    # Keep groups with the most rows to avoid creating an excessively large report.
    if "count" in summary.columns.get_level_values(1):
        summary = summary.sort_values((available_values[0], "count"), ascending=False)
    save_table(summary.head(top_n), output_path)


def run_eda(input_path: Path, output_dir: Path) -> None:
    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}\n"
            "Place the CSV at data/'Zomato Dataset.csv' or pass --input."
        )

    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Read all fields first; pandas will infer numeric and categorical types.
    df = pd.read_csv(input_path, low_memory=False)
    print("=" * 72)
    print("ZOMATO DATASET — EXPLORATORY DATA ANALYSIS")
    print("=" * 72)
    print(f"File: {input_path}")
    print(f"Rows: {df.shape[0]:,} | Columns: {df.shape[1]:,}")
    print("\nFirst five rows:\n", df.head().to_string(index=False))
    print("\nData types:\n", df.dtypes.to_string())

    # 1. Structural overview
    overview = pd.DataFrame(
        {
            "data_type": df.dtypes.astype(str),
            "non_null_count": df.notna().sum(),
            "missing_count": df.isna().sum(),
            "missing_percent": (df.isna().mean() * 100).round(2),
            "unique_values": df.nunique(dropna=True),
        }
    )
    save_table(overview, tables_dir / "column_overview.csv")

    missing = overview[["missing_count", "missing_percent"]].sort_values(
        "missing_count", ascending=False
    )
    save_table(missing, tables_dir / "missing_values.csv")

    duplicate_count = int(df.duplicated().sum())
    quality = pd.DataFrame(
        {
            "metric": ["rows", "columns", "duplicate_rows"],
            "value": [df.shape[0], df.shape[1], duplicate_count],
        }
    )
    save_table(quality, tables_dir / "data_quality_summary.csv", index=False)
    print(f"\nDuplicate rows: {duplicate_count:,}")

    # 2. Descriptive statistics
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if numeric_columns:
        save_table(
            df[numeric_columns].describe().T,
            tables_dir / "numeric_descriptive_statistics.csv",
        )

        # Numeric correlation matrix and heatmap.
        correlation = df[numeric_columns].corr(numeric_only=True)
        save_table(correlation, tables_dir / "numeric_correlation_matrix.csv")
        if correlation.shape[0] >= 2:
            # Make the plot readable for datasets with many numeric columns.
            figure_size = max(10, min(18, 0.65 * len(numeric_columns)))
            plt.figure(figsize=(figure_size, figure_size * 0.8))
            sns.heatmap(
                correlation,
                cmap="coolwarm",
                center=0,
                annot=len(numeric_columns) <= 12,
                fmt=".2f",
                square=False,
            )
            plt.title("Correlation Heatmap — Numeric Features")
            save_figure(figures_dir / "correlation_heatmap.png")

    if categorical_columns:
        cat_summary = pd.DataFrame(
            {
                "unique_values": df[categorical_columns].nunique(dropna=True),
                "missing_values": df[categorical_columns].isna().sum(),
            }
        )
        save_table(cat_summary, tables_dir / "categorical_summary.csv")

        for column in categorical_columns:
            counts = (
                df[column].fillna("Missing").astype(str)
                .value_counts()
                .head(30)
                .rename_axis(column)
                .reset_index(name="record_count")
            )
            safe_name = "".join(
                char.lower() if char.isalnum() else "_" for char in column
            ).strip("_")
            save_table(counts, tables_dir / f"frequency_{safe_name}.csv", index=False)

    # 3. Numeric distributions
    numeric_distribution_plots(df, numeric_columns, figures_dir)

    # 4. Common categorical breakdowns
    for column in ["City", "Cuisine", "Restaurant_Name", "Place_Name", "Best_Seller"]:
        top_category_plot(
            df,
            column,
            figures_dir / f"top_{column.lower()}.png",
            f"Top {column.replace('_', ' ')} Categories",
        )

    # 5. Domain-oriented summaries, conditional on available columns
    rating_price_vote_columns = [
        "Dining_Rating",
        "Delivery_Rating",
        "Average_Rating",
        "Prices",
        "Votes",
        "Total_Votes",
    ]
    grouped_summary(
        df,
        "City",
        rating_price_vote_columns,
        tables_dir / "city_summary.csv",
    )
    grouped_summary(
        df,
        "Cuisine",
        rating_price_vote_columns,
        tables_dir / "cuisine_summary.csv",
    )
    grouped_summary(
        df,
        "Restaurant_Name",
        rating_price_vote_columns,
        tables_dir / "restaurant_summary_top20.csv",
    )

    # Price vs rating and votes vs rating scatterplots.
    scatter_pairs = [
        ("Prices", "Average_Rating"),
        ("Votes", "Average_Rating"),
        ("Dining_Rating", "Delivery_Rating"),
    ]
    for x_col, y_col in scatter_pairs:
        if x_col in df.columns and y_col in df.columns:
            plot_data = df[[x_col, y_col]].dropna()
            if len(plot_data) > 5000:
                plot_data = plot_data.sample(5000, random_state=42)
            if not plot_data.empty:
                plt.figure(figsize=(8, 5))
                sns.scatterplot(data=plot_data, x=x_col, y=y_col, alpha=0.45, color="#4C72B0")
                plt.title(f"{y_col.replace('_', ' ')} vs {x_col.replace('_', ' ')}")
                save_figure(
                    figures_dir / f"scatter_{x_col.lower()}_vs_{y_col.lower()}.png"
                )

    # Best-seller comparison, where available.
    if "Best_Seller" in df.columns and "Prices" in df.columns:
        plt.figure(figsize=(9, 5))
        sns.boxplot(data=df, x="Best_Seller", y="Prices", color="#4C72B0")
        plt.title("Item Price by Best-Seller Status")
        plt.xticks(rotation=20, ha="right")
        save_figure(figures_dir / "price_by_best_seller.png")

    if "Best_Seller" in df.columns and "Average_Rating" in df.columns:
        best_seller_summary = (
            df.groupby("Best_Seller", dropna=False)
            .agg(
                item_count=("Best_Seller", "size"),
                mean_rating=("Average_Rating", "mean"),
                median_rating=("Average_Rating", "median"),
                mean_price=("Prices", "mean") if "Prices" in df.columns else
                ("Average_Rating", "mean"),
            )
            .sort_values("item_count", ascending=False)
        )
        save_table(best_seller_summary, tables_dir / "best_seller_summary.csv")

    print("\nEDA completed successfully.")
    print(f"Tables saved to: {tables_dir.resolve()}")
    print(f"Figures saved to: {figures_dir.resolve()}")


if __name__ == "__main__":
    args = parse_args()
    run_eda(args.input, args.output)
