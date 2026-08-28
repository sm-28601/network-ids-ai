"""
UNSW-NB15 PREPROCESSING
=======================

Purpose:
    Prepare raw UNSW-NB15 CSV files for integration with the
    existing CIC-IDS2017 Network IDS project.

Input:
    data/raw/UNSWNB15/
        UNSW-NB15_1.csv
        UNSW-NB15_2.csv
        UNSW-NB15_3.csv
        UNSW-NB15_4.csv

Output:
    data/processed/UNSWNB15/
        unsw_processed.csv
        unsw_X.csv
        unsw_y.csv

Important:
    The downloaded UNSW files are headerless and contain 49 columns.
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "UNSWNB15"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "UNSWNB15"

FILES = [
    "UNSW-NB15_1.csv",
    "UNSW-NB15_2.csv",
    "UNSW-NB15_3.csv",
    "UNSW-NB15_4.csv",
]


# ============================================================
# 49-COLUMN UNSW-NB15 SCHEMA
# ============================================================
#
# Your downloaded files contain 49 columns.
#
# The first 38 are the normal UNSW flow/features,
# followed by additional fields in this particular raw version,
# and finally attack category + binary label.
#
# We deliberately keep all 49 columns first and then identify
# the final label columns safely.
# ============================================================

UNSW_COLUMNS = [
    "srcip",
    "sport",
    "dstip",
    "dsport",
    "proto",
    "state",
    "dur",
    "sbytes",
    "dbytes",
    "sttl",
    "dttl",
    "sloss",
    "dloss",
    "service",
    "sload",
    "dload",
    "spkts",
    "dpkts",
    "swin",
    "dwin",
    "stcpb",
    "dtcpb",
    "smeansz",
    "dmeansz",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",

    # Additional columns present in the downloaded 49-column files
    "extra_1",
    "extra_2",
    "extra_3",
    "extra_4",
    "extra_5",
    "extra_6",
    "extra_7",
    "extra_8",
    "extra_9",

    # Labels
    "attack_cat",
    "label",
]


# ============================================================
# HELPER
# ============================================================

def print_separator(title=None):
    print("\n" + "=" * 70)

    if title:
        print(title)

    print("=" * 70)


# ============================================================
# LOAD ONE FILE
# ============================================================

def load_unsw_file(file_path):
    """
    Load one raw UNSW-NB15 file.

    The downloaded files are headerless.
    Therefore header=None is mandatory.
    """

    print("\n" + "-" * 70)
    print(f"LOADING: {file_path.name}")
    print("-" * 70)

    # --------------------------------------------------------
    # Read raw CSV
    # --------------------------------------------------------

    df = pd.read_csv(
        file_path,
        header=None,
        low_memory=False
    )

    print(f"Rows loaded    : {len(df):,}")
    print(f"Columns loaded : {len(df.columns)}")

    # --------------------------------------------------------
    # Verify column count
    # --------------------------------------------------------

    if len(df.columns) != 49:

        raise ValueError(
            f"{file_path.name}: Expected 49 columns, "
            f"got {len(df.columns)}"
        )

    # --------------------------------------------------------
    # Assign correct column names
    # --------------------------------------------------------

    df.columns = UNSW_COLUMNS

    # --------------------------------------------------------
    # Check labels
    # --------------------------------------------------------

    print(f"attack_cat column: {df['attack_cat'].name}")
    print(f"label column     : {df['label'].name}")

    return df


# ============================================================
# LOAD ALL FILES
# ============================================================

def load_all_files():

    print_separator("LOADING UNSW-NB15 DATA")

    dataframes = []

    for filename in FILES:

        file_path = RAW_DIR / filename

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing UNSW file:\n{file_path}"
            )

        df = load_unsw_file(file_path)

        dataframes.append(df)

    print_separator("COMBINING UNSW-NB15 FILES")

    df = pd.concat(
        dataframes,
        axis=0,
        ignore_index=True
    )

    print(f"Combined shape: {df.shape}")

    return df


# ============================================================
# CLEAN COLUMN NAMES
# ============================================================

def clean_column_names(df):

    print_separator("CLEANING COLUMN NAMES")

    df.columns = (
        df.columns
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    return df


# ============================================================
# CLEAN LABELS
# ============================================================

def prepare_labels(df):

    print_separator("PREPARING LABELS")

    # --------------------------------------------------------
    # Attack category
    # --------------------------------------------------------

    if "attack_cat" not in df.columns:

        raise ValueError(
            "attack_cat column not found after schema assignment."
        )

    if "label" not in df.columns:

        raise ValueError(
            "label column not found after schema assignment."
        )

    # --------------------------------------------------------
    # Clean attack category
    # --------------------------------------------------------

    df["attack_cat"] = (
        df["attack_cat"]
        .astype(str)
        .str.strip()
    )

    # Empty / NaN-like attack categories
    df["attack_cat"] = df["attack_cat"].replace(
        {
            "": "Normal",
            "nan": "Normal",
            "NaN": "Normal",
            "None": "Normal",
        }
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # UNSW uses '-' for normal traffic in attack_cat.
    # --------------------------------------------------------

    df["attack_cat"] = df["attack_cat"].replace(
        {
            "-": "Normal",
            "normal": "Normal",
            "Normal": "Normal",
        }
    )

    # --------------------------------------------------------
    # Convert binary label
    # --------------------------------------------------------

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    # Missing binary labels are treated as normal only if
    # attack_cat says Normal.
    df["label"] = df["label"].fillna(0)

    df["label"] = df["label"].astype(int)

    # --------------------------------------------------------
    # Binary label safety
    # --------------------------------------------------------

    df["Binary_Label"] = df["label"].apply(
        lambda x: 1 if x == 1 else 0
    )

    # --------------------------------------------------------
    # Show distribution
    # --------------------------------------------------------

    print("\nAttack category distribution:")

    attack_counts = df["attack_cat"].value_counts(
        dropna=False
    )

    for label, count in attack_counts.items():

        percentage = (
            count / len(df)
        ) * 100

        print(
            f"{str(label):30} "
            f"{count:10,} "
            f"({percentage:7.3f}%)"
        )

    print("\nBinary distribution:")

    print(
        df["Binary_Label"]
        .value_counts()
        .sort_index()
    )

    return df


# ============================================================
# REMOVE UNUSED / CORRUPTED COLUMNS
# ============================================================

def clean_extra_columns(df):

    print_separator("REMOVING NON-FEATURE COLUMNS")

    # IP addresses are identifiers rather than useful numerical
    # ML features for our current cross-dataset pipeline.
    columns_to_drop = [
        "srcip",
        "dstip",
    ]

    existing = [
        col for col in columns_to_drop
        if col in df.columns
    ]

    if existing:

        print("Removing:")
        for col in existing:
            print(f"  - {col}")

        df = df.drop(
            columns=existing
        )

    # --------------------------------------------------------
    # Remove duplicate rows
    # --------------------------------------------------------

    before = len(df)

    duplicate_count = df.duplicated().sum()

    print(
        f"\nDuplicate rows: {duplicate_count:,}"
    )

    if duplicate_count > 0:

        df = df.drop_duplicates(
            ignore_index=True
        )

    after = len(df)

    print(
        f"Rows before: {before:,}"
    )

    print(
        f"Rows after : {after:,}"
    )

    return df


# ============================================================
# CONVERT NUMERIC FEATURES
# ============================================================

def clean_numeric_features(df):

    print_separator("CLEANING NUMERIC FEATURES")

    # --------------------------------------------------------
    # Labels should NOT be treated as features
    # --------------------------------------------------------

    protected_columns = {
        "attack_cat",
        "label",
        "Binary_Label",
    }

    feature_columns = [
        col for col in df.columns
        if col not in protected_columns
    ]

    # --------------------------------------------------------
    # Convert columns intelligently
    # --------------------------------------------------------

    categorical_columns = []

    for column in feature_columns:

        # Try numeric conversion
        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        numeric_ratio = converted.notna().mean()

        # If almost all values are numeric,
        # keep it numeric.
        if numeric_ratio >= 0.95:

            df[column] = converted

        else:

            categorical_columns.append(column)

    print(
        f"Categorical feature columns: "
        f"{len(categorical_columns)}"
    )

    if categorical_columns:

        for column in categorical_columns:

            print(
                f"Encoding: {column}"
            )

            # ------------------------------------------------
            # Category encoding
            # ------------------------------------------------

            df[column] = (
                df[column]
                .astype(str)
                .fillna("unknown")
            )

            categories = {
                value: index
                for index, value
                in enumerate(
                    sorted(
                        df[column].unique()
                    )
                )
            }

            df[column] = (
                df[column]
                .map(categories)
                .astype(float)
            )

    # --------------------------------------------------------
    # Replace infinity
    # --------------------------------------------------------

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # --------------------------------------------------------
    # Fill missing numeric values
    # --------------------------------------------------------

    missing_before = int(
        df[feature_columns]
        .isna()
        .sum()
        .sum()
    )

    print(
        f"Missing values before: "
        f"{missing_before:,}"
    )

    for column in feature_columns:

        if df[column].isna().any():

            median = df[column].median()

            if pd.isna(median):

                median = 0

            df[column] = (
                df[column]
                .fillna(median)
            )

    missing_after = int(
        df[feature_columns]
        .isna()
        .sum()
        .sum()
    )

    print(
        f"Missing values after : "
        f"{missing_after:,}"
    )

    return df


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_dataset(df):

    print_separator("FINAL VALIDATION")

    print(
        f"Rows    : {len(df):,}"
    )

    print(
        f"Columns : {len(df.columns)}"
    )

    # --------------------------------------------------------
    # Feature columns
    # --------------------------------------------------------

    excluded = {
        "attack_cat",
        "label",
        "Binary_Label",
    }

    feature_columns = [
        col for col in df.columns
        if col not in excluded
    ]

    print(
        f"Features: {len(feature_columns)}"
    )

    # --------------------------------------------------------
    # Check missing values
    # --------------------------------------------------------

    missing = (
        df[feature_columns]
        .isna()
        .sum()
        .sum()
    )

    print(
        f"Missing feature values: {missing:,}"
    )

    # --------------------------------------------------------
    # Attack distribution
    # --------------------------------------------------------

    print("\nAttack distribution:")

    attack_distribution = (
        df["attack_cat"]
        .value_counts()
    )

    for label, count in attack_distribution.items():

        percentage = (
            count / len(df)
        ) * 100

        print(
            f"{str(label):30} "
            f"{count:10,} "
            f"({percentage:7.3f}%)"
        )

    # --------------------------------------------------------
    # Binary distribution
    # --------------------------------------------------------

    print("\nBinary distribution:")

    print(
        df["Binary_Label"]
        .value_counts()
        .sort_index()
    )

    return feature_columns


# ============================================================
# SAVE DATA
# ============================================================

def save_dataset(df, feature_columns):

    print_separator("SAVING UNSW-NB15 DATA")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # X
    # --------------------------------------------------------

    X = df[feature_columns].copy()

    # --------------------------------------------------------
    # y
    # --------------------------------------------------------

    y = df[
        [
            "attack_cat",
            "label",
            "Binary_Label",
        ]
    ].copy()

    # --------------------------------------------------------
    # Full processed dataset
    # --------------------------------------------------------

    processed_path = (
        OUTPUT_DIR /
        "unsw_processed.csv"
    )

    df.to_csv(
        processed_path,
        index=False
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    X_path = (
        OUTPUT_DIR /
        "unsw_X.csv"
    )

    X.to_csv(
        X_path,
        index=False
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    y_path = (
        OUTPUT_DIR /
        "unsw_y.csv"
    )

    y.to_csv(
        y_path,
        index=False
    )

    print(
        f"✓ {processed_path}"
    )

    print(
        f"✓ {X_path}"
    )

    print(
        f"✓ {y_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 + UNSW-NB15")
    print("UNSW-NB15 PREPROCESSING")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nRaw directory:")
    print(RAW_DIR)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    # --------------------------------------------------------
    # Check raw directory
    # --------------------------------------------------------

    if not RAW_DIR.exists():

        raise FileNotFoundError(
            f"Raw UNSW directory does not exist:\n{RAW_DIR}"
        )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = load_all_files()

    # --------------------------------------------------------
    # Clean names
    # --------------------------------------------------------

    df = clean_column_names(df)

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    df = prepare_labels(df)

    # --------------------------------------------------------
    # Remove identifiers / duplicates
    # --------------------------------------------------------

    df = clean_extra_columns(df)

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    df = clean_numeric_features(df)

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    feature_columns = validate_dataset(df)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_dataset(
        df,
        feature_columns
    )

    # --------------------------------------------------------
    # Complete
    # --------------------------------------------------------

    print_separator(
        "UNSW-NB15 PREPROCESSING COMPLETED"
    )

    print(
        "\nNext step:"
    )

    print(
        "Check UNSW/CIC feature compatibility "
        "before feature selection."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()