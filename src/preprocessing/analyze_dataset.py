import os
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = os.path.join(
    "data",
    "processed",
    "CICIDS2017_combined.csv"
)


# ============================================================
# MAIN ANALYSIS
# ============================================================

def analyze_dataset():

    print("=" * 70)
    print("CIC-IDS2017 COMBINED DATASET ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # Check dataset
    # --------------------------------------------------------

    if not os.path.exists(DATASET_PATH):

        print("\nERROR: Combined dataset not found!")
        print(f"Expected path: {DATASET_PATH}")
        return

    print("\nLoading dataset...")

    df = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully.")

    # --------------------------------------------------------
    # Basic information
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("1. BASIC INFORMATION")
    print("=" * 70)

    print(f"\nRows:    {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    # --------------------------------------------------------
    # Identify label column
    # --------------------------------------------------------

    if " Label" in df.columns:
        label_column = " Label"
    elif "Label" in df.columns:
        label_column = "Label"
    else:
        print("\nERROR: Label column not found.")
        return

    print(f"Label column: '{label_column}'")

    feature_columns = [
        col for col in df.columns
        if col != label_column
    ]

    print(f"Feature columns: {len(feature_columns)}")

    # --------------------------------------------------------
    # Label distribution
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("2. LABEL DISTRIBUTION")
    print("=" * 70)

    label_counts = df[label_column].value_counts()

    print()

    for label, count in label_counts.items():

        percentage = (
            count / len(df)
        ) * 100

        print(
            f"{str(label):35s}"
            f"{count:12,} "
            f"({percentage:6.2f}%)"
        )

    # --------------------------------------------------------
    # Number of classes
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("3. CLASS INFORMATION")
    print("=" * 70)

    number_of_classes = df[label_column].nunique()

    print(
        f"\nNumber of unique classes: "
        f"{number_of_classes}"
    )

    # --------------------------------------------------------
    # Imbalance ratio
    # --------------------------------------------------------

    largest_class = label_counts.iloc[0]
    smallest_class = label_counts.iloc[-1]

    imbalance_ratio = (
        largest_class / smallest_class
    )

    print(
        f"Largest class:  {label_counts.index[0]}"
    )

    print(
        f"Largest class count: "
        f"{largest_class:,}"
    )

    print(
        f"Smallest class: {label_counts.index[-1]}"
    )

    print(
        f"Smallest class count: "
        f"{smallest_class:,}"
    )

    print(
        f"\nImbalance ratio: "
        f"{imbalance_ratio:.2f}:1"
    )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("4. MISSING VALUES")
    print("=" * 70)

    missing_values = df.isnull().sum()

    total_missing = missing_values.sum()

    print(
        f"\nTotal missing values: "
        f"{total_missing:,}"
    )

    if total_missing > 0:

        print("\nColumns containing missing values:")

        for column, count in missing_values[
            missing_values > 0
        ].items():

            print(
                f"  {column}: {count:,}"
            )

    else:

        print("✓ No missing values")

    # --------------------------------------------------------
    # Infinite values
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("5. INFINITE VALUES")
    print("=" * 70)

    numeric_df = df[
        feature_columns
    ].select_dtypes(
        include=[np.number]
    )

    infinite_counts = np.isinf(
        numeric_df
    ).sum()

    total_infinite = infinite_counts.sum()

    print(
        f"\nTotal infinite values: "
        f"{total_infinite:,}"
    )

    if total_infinite > 0:

        print("\nColumns containing infinite values:")

        for column, count in infinite_counts[
            infinite_counts > 0
        ].items():

            print(
                f"  {column}: {count:,}"
            )

    else:

        print("✓ No infinite values")

    # --------------------------------------------------------
    # Duplicate rows
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("6. DUPLICATE ROWS")
    print("=" * 70)

    duplicates = df.duplicated().sum()

    print(
        f"\nDuplicate rows: "
        f"{duplicates:,}"
    )

    # --------------------------------------------------------
    # Data types
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("7. DATA TYPES")
    print("=" * 70)

    numeric_features = df[
        feature_columns
    ].select_dtypes(
        include=[np.number]
    ).columns

    non_numeric_features = df[
        feature_columns
    ].select_dtypes(
        exclude=[np.number]
    ).columns

    print(
        f"\nNumeric features: "
        f"{len(numeric_features)}"
    )

    print(
        f"Non-numeric features: "
        f"{len(non_numeric_features)}"
    )

    if len(non_numeric_features) > 0:

        print("\nNon-numeric features:")

        for column in non_numeric_features:

            print(f"  - {column}")

    # --------------------------------------------------------
    # Constant features
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("8. CONSTANT FEATURES")
    print("=" * 70)

    constant_features = []

    for column in feature_columns:

        if df[column].nunique() <= 1:

            constant_features.append(column)

    print(
        f"\nConstant features: "
        f"{len(constant_features)}"
    )

    if constant_features:

        for column in constant_features:

            print(f"  - {column}")

    else:

        print("✓ No constant features")

    # --------------------------------------------------------
    # Unique values per feature
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("9. FEATURE CARDINALITY")
    print("=" * 70)

    cardinality = (
        df[feature_columns]
        .nunique()
        .sort_values()
    )

    print(
        "\nFeatures with the fewest unique values:"
    )

    print(
        cardinality.head(15).to_string()
    )

    # --------------------------------------------------------
    # Statistical summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("10. STATISTICAL SUMMARY")
    print("=" * 70)

    print(
        "\nBasic statistics for numeric features:"
    )

    print(
        numeric_df.describe()
        .T[
            ["count", "mean", "std", "min", "max"]
        ]
        .head(20)
        .to_string()
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print(
        f"\nDataset size: "
        f"{len(df):,} rows × {len(df.columns)} columns"
    )

    print(
        f"Number of classes: "
        f"{number_of_classes}"
    )

    print(
        f"Number of features: "
        f"{len(feature_columns)}"
    )

    print(
        f"Imbalance ratio: "
        f"{imbalance_ratio:.2f}:1"
    )

    print(
        f"Missing values: "
        f"{total_missing:,}"
    )

    print(
        f"Infinite values: "
        f"{total_infinite:,}"
    )

    print(
        f"Duplicate rows: "
        f"{duplicates:,}"
    )

    print("\n✓ Dataset analysis completed.")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    analyze_dataset()