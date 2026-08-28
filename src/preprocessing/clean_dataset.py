"""
src/preprocessing/clean_dataset.py

Step 3.2 — Dataset Cleaning (CIC-IDS2017)

Reads each raw CIC-IDS2017 CSV from data/raw/CICIDS2017/, cleans it,
and writes a cleaned copy to data/processed/CICIDS2017/.

Raw files are NEVER modified. Run from the project root
(network-ids-ai/) so the relative paths resolve correctly.
"""

import os
import glob
import numpy as np
import pandas as pd

RAW_DIR = os.path.join("data", "raw", "CICIDS2017")
PROCESSED_DIR = os.path.join("data", "processed", "CICIDS2017")

LABEL_COL = "Label"


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from column names."""
    df.columns = [c.strip() for c in df.columns]
    return df


def clean_label_column(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from label values so e.g. ' BENIGN' == 'BENIGN'."""
    if LABEL_COL in df.columns:
        df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    return df


def replace_infinite_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +inf/-inf with NaN so they can be handled like normal
    missing values. These mostly show up in Flow Bytes/s and
    Flow Packets/s when Flow Duration is 0."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    return df


def drop_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    return df, removed


def drop_missing_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    df = df[df[LABEL_COL].notna() & (df[LABEL_COL] != "") & (df[LABEL_COL] != "nan")]
    removed = before - len(df)
    return df, removed


def fill_missing_numeric(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Fill remaining NaNs in numeric columns with the column median.
    Median is used instead of mean because flow features (e.g. duration,
    byte counts) are heavily skewed by outliers."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    missing_before = int(df[numeric_cols].isna().sum().sum())
    for col in numeric_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
    return df, missing_before


def clean_file(input_path: str, output_path: str) -> dict:
    df = pd.read_csv(input_path, low_memory=False)
    rows_in = len(df)

    df = clean_column_names(df)
    df = clean_label_column(df)
    df = replace_infinite_values(df)
    df, dup_removed = drop_duplicate_rows(df)
    df, label_removed = drop_missing_labels(df)
    df, missing_filled = fill_missing_numeric(df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

    return {
        "file": os.path.basename(input_path),
        "rows_in": rows_in,
        "rows_out": len(df),
        "duplicates_removed": dup_removed,
        "missing_label_rows_removed": label_removed,
        "numeric_values_filled": missing_filled,
    }


def main():
    raw_files = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))

    if not raw_files:
        print(f"No CSV files found in {RAW_DIR}. Check your path/working directory.")
        return

    print(f"Found {len(raw_files)} raw file(s). Cleaning...\n")

    summaries = []
    for path in raw_files:
        out_path = os.path.join(PROCESSED_DIR, os.path.basename(path))
        summary = clean_file(path, out_path)
        summaries.append(summary)
        print(
            f"  {summary['file']:<55} "
            f"{summary['rows_in']:>8} -> {summary['rows_out']:>8} rows  "
            f"(dupes removed: {summary['duplicates_removed']}, "
            f"bad-label rows removed: {summary['missing_label_rows_removed']}, "
            f"numeric values filled: {summary['numeric_values_filled']})"
        )

    total_in = sum(s["rows_in"] for s in summaries)
    total_out = sum(s["rows_out"] for s in summaries)
    total_dupes = sum(s["duplicates_removed"] for s in summaries)
    total_bad_labels = sum(s["missing_label_rows_removed"] for s in summaries)
    total_filled = sum(s["numeric_values_filled"] for s in summaries)

    print("\n--- Cleaning Summary ---")
    print(f"Files processed:          {len(summaries)}")
    print(f"Total rows before:        {total_in}")
    print(f"Total rows after:         {total_out}")
    print(f"Total duplicates removed: {total_dupes}")
    print(f"Total bad-label rows removed: {total_bad_labels}")
    print(f"Total numeric values filled:  {total_filled}")
    print(f"\nCleaned files written to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()