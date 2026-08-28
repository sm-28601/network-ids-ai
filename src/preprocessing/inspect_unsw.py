"""
UNSW-NB15 Dataset Inspection
Phase 1 - Data & Preprocessing

Purpose:
    Inspect all UNSW-NB15 CSV files before preprocessing/integration.

Input:
    data/raw/UNSWNB15/UNSW-NB15_1.csv
    data/raw/UNSWNB15/UNSW-NB15_2.csv
    data/raw/UNSWNB15/UNSW-NB15_3.csv
    data/raw/UNSWNB15/UNSW-NB15_4.csv

Output:
    Prints dataset shape, columns, data types,
    missing values, labels and attack distribution.
"""

from pathlib import Path
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "UNSWNB15"


FILES = [
    DATA_DIR / "UNSW-NB15_1.csv",
    DATA_DIR / "UNSW-NB15_2.csv",
    DATA_DIR / "UNSW-NB15_3.csv",
    DATA_DIR / "UNSW-NB15_4.csv",
]


# ============================================================
# DISPLAY HELPERS
# ============================================================

def print_separator():
    print("-" * 70)


def inspect_file(file_path):
    print()
    print("=" * 70)
    print(f"FILE: {file_path.name}")
    print("=" * 70)

    if not file_path.exists():
        print(f"ERROR: File not found:")
        print(file_path)
        return None

    print(f"File size: {file_path.stat().st_size / (1024 * 1024):.2f} MB")

    # --------------------------------------------------------
    # Read file
    # --------------------------------------------------------

    try:
        df = pd.read_csv(
            file_path,
            low_memory=False
        )
    except Exception as e:
        print(f"ERROR while reading file:")
        print(e)
        return None

    # --------------------------------------------------------
    # Basic information
    # --------------------------------------------------------

    print()
    print("DATASET SHAPE")
    print_separator()

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")

    # --------------------------------------------------------
    # Columns
    # --------------------------------------------------------

    print()
    print("COLUMNS")
    print_separator()

    for i, column in enumerate(df.columns, start=1):
        print(f"{i:3}. {column}")

    # --------------------------------------------------------
    # Data types
    # --------------------------------------------------------

    print()
    print("DATA TYPES")
    print_separator()

    print(df.dtypes.to_string())

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    print()
    print("MISSING VALUES")
    print_separator()

    missing = df.isnull().sum()

    missing = missing[missing > 0]

    if len(missing) == 0:
        print("No missing values detected.")
    else:
        print(missing.to_string())

    # --------------------------------------------------------
    # Find possible label columns
    # --------------------------------------------------------

    print()
    print("POSSIBLE LABEL COLUMNS")
    print_separator()

    possible_labels = []

    for column in df.columns:
        column_lower = column.lower()

        if (
            "label" in column_lower
            or "attack" in column_lower
            or column_lower == "class"
            or column_lower == "category"
        ):
            possible_labels.append(column)

    if possible_labels:
        for column in possible_labels:
            print(f"\nColumn: {column}")
            print(f"Unique values: {df[column].nunique(dropna=False)}")

            print("\nValue distribution:")
            print(
                df[column]
                .value_counts(dropna=False)
                .head(30)
                .to_string()
            )
    else:
        print("No obvious label column found.")

    # --------------------------------------------------------
    # Sample rows
    # --------------------------------------------------------

    print()
    print("FIRST 5 ROWS")
    print_separator()

    print(df.head().to_string())

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("UNSW-NB15 DATASET INSPECTION")
    print("PHASE 1 - DATA & PREPROCESSING")
    print("=" * 70)

    print()
    print(f"Project root:")
    print(PROJECT_ROOT)

    print()
    print(f"UNSW-NB15 directory:")
    print(DATA_DIR)

    print()
    print("CHECKING FILES")
    print_separator()

    existing_files = []

    for file_path in FILES:

        if file_path.exists():

            size_mb = file_path.stat().st_size / (1024 * 1024)

            print(
                f"✓ {file_path.name:<25} "
                f"{size_mb:>8.2f} MB"
            )

            existing_files.append(file_path)

        else:

            print(
                f"✗ MISSING: {file_path.name}"
            )

    print()

    if not existing_files:

        print("=" * 70)
        print("ERROR")
        print("=" * 70)

        print(
            "No UNSW-NB15 CSV files were found."
        )

        print(
            "\nExpected location:"
        )

        print(DATA_DIR)

        return

    # --------------------------------------------------------
    # Inspect each file
    # --------------------------------------------------------

    dataframes = []

    for file_path in existing_files:

        df = inspect_file(file_path)

        if df is not None:
            dataframes.append(df)

    # --------------------------------------------------------
    # Combined overview
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("COMBINED DATASET OVERVIEW")
    print("=" * 70)

    total_rows = 0

    for df in dataframes:
        total_rows += len(df)

    print()
    print(f"Files successfully loaded : {len(dataframes)}")
    print(f"Total rows                : {total_rows:,}")

    if dataframes:

        first_columns = list(dataframes[0].columns)

        print(
            f"Columns in first file     : "
            f"{len(first_columns)}"
        )

        # Check whether all files have identical columns

        all_same_columns = True

        for df in dataframes[1:]:

            if list(df.columns) != first_columns:
                all_same_columns = False
                break

        print(
            f"Same column structure     : "
            f"{'YES' if all_same_columns else 'NO'}"
        )

        if not all_same_columns:

            print()
            print("WARNING:")
            print(
                "The four files do not have identical "
                "column structures."
            )

    print()
    print("=" * 70)
    print("INSPECTION COMPLETED")
    print("=" * 70)

    print()
    print("IMPORTANT:")
    print(
        "Do NOT combine or preprocess UNSW-NB15 yet."
    )

    print(
        "First review the output above so we can "
        "design the correct integration pipeline."
    )


if __name__ == "__main__":
    main()