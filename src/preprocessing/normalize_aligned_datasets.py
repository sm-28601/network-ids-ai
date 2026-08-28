"""
CIC-IDS2017 + UNSW-NB15
CROSS-DATASET NORMALIZATION

Purpose:
    Normalize the already aligned CIC and UNSW datasets so that
    cross-dataset transfer learning can be performed fairly.

Input:
    data/processed/aligned/cic_aligned_X.csv
    data/processed/aligned/unsw_aligned_X.csv

Output:
    data/processed/aligned_normalized/cic_normalized_X.csv
    data/processed/aligned_normalized/unsw_normalized_X.csv
    data/processed/aligned_normalized/normalization_metadata.json

Method:
    Dataset-wise StandardScaler.

Why:
    CIC-IDS2017 is already scaled while UNSW-NB15 is largely
    in its original numerical scale. Direct comparison would
    therefore be misleading.

Important:
    The normalization is performed independently for each
    dataset. This is domain normalization, not target-aware
    preprocessing.
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "aligned_normalized"

CIC_INPUT = INPUT_DIR / "cic_aligned_X.csv"
UNSW_INPUT = INPUT_DIR / "unsw_aligned_X.csv"

CIC_OUTPUT = OUTPUT_DIR / "cic_normalized_X.csv"
UNSW_OUTPUT = OUTPUT_DIR / "unsw_normalized_X.csv"

METADATA_OUTPUT = OUTPUT_DIR / "normalization_metadata.json"


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file does not exist:\n{path}"
        )


def validate_dataframe(df, name):
    """
    Validate the aligned dataframe.
    """

    print(f"\n{name} validation:")

    if df.empty:
        raise ValueError(f"{name} dataset is empty.")

    if df.columns.duplicated().any():
        duplicated = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(
            f"{name} contains duplicated columns: {duplicated}"
        )

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")

    # Check missing values
    missing = int(df.isnull().sum().sum())

    print(f"Missing values: {missing:,}")

    if missing > 0:
        raise ValueError(
            f"{name} contains missing values."
        )

    # Check numeric
    non_numeric = df.select_dtypes(
        exclude=[np.number]
    ).columns.tolist()

    if non_numeric:
        raise ValueError(
            f"{name} contains non-numeric columns:\n"
            f"{non_numeric}"
        )

    # Check infinity
    values = df.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name} contains NaN or infinite values."
        )

    print(f"✓ {name} contains only finite numeric values")


def load_dataset(path, name):
    print(f"\nLoading {name}:")
    print(path)

    start = time.time()

    df = pd.read_csv(path)

    elapsed = time.time() - start

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")
    print(f"Load time: {elapsed:.2f} seconds")

    return df


def print_statistics(df, name):
    """
    Print mean and standard deviation after normalization.
    """

    print_header(f"{name} NORMALIZATION CHECK")

    means = df.mean()
    stds = df.std()

    print("\nFeature statistics:")

    for feature in df.columns:

        print(
            f"{feature:35} "
            f"mean={means[feature]:10.5f} "
            f"std={stds[feature]:10.5f}"
        )


def normalize_dataset(df, name):
    """
    Apply StandardScaler independently to one dataset.
    """

    print_header(f"NORMALIZING {name}")

    scaler = StandardScaler()

    values = df.to_numpy(dtype=np.float64)

    print("Fitting StandardScaler...")

    start = time.time()

    normalized_values = scaler.fit_transform(values)

    elapsed = time.time() - start

    normalized_df = pd.DataFrame(
        normalized_values,
        columns=df.columns,
        index=df.index
    )

    print(f"Normalization time: {elapsed:.2f} seconds")

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if not np.isfinite(
        normalized_df.to_numpy()
    ).all():

        raise ValueError(
            f"{name} normalization produced invalid values."
        )

    print("✓ Normalized values are finite")

    return normalized_df, scaler


def save_dataset(df, path):
    """
    Save normalized dataset.
    """

    print(f"\nSaving:")
    print(path)

    df.to_csv(
        path,
        index=False
    )

    print("✓ Saved")


# ============================================================
# MAIN
# ============================================================

def main():

    print_header(
        "CIC-IDS2017 + UNSW-NB15\n"
        "CROSS-DATASET NORMALIZATION"
    )

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nInput directory:")
    print(INPUT_DIR)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    # --------------------------------------------------------
    # CHECK INPUTS
    # --------------------------------------------------------

    print_header("CHECKING INPUT FILES")

    check_file(CIC_INPUT)
    print(f"✓ {CIC_INPUT}")

    check_file(UNSW_INPUT)
    print(f"✓ {UNSW_INPUT}")

    # --------------------------------------------------------
    # CREATE OUTPUT DIRECTORY
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    print_header("LOADING ALIGNED DATASETS")

    cic_df = load_dataset(
        CIC_INPUT,
        "CIC-IDS2017"
    )

    unsw_df = load_dataset(
        UNSW_INPUT,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # VALIDATE DATASETS
    # --------------------------------------------------------

    print_header("VALIDATING INPUT DATA")

    validate_dataframe(
        cic_df,
        "CIC-IDS2017"
    )

    validate_dataframe(
        unsw_df,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # CHECK FEATURE ALIGNMENT
    # --------------------------------------------------------

    print_header("CHECKING FEATURE ALIGNMENT")

    cic_features = list(cic_df.columns)
    unsw_features = list(unsw_df.columns)

    if cic_features != unsw_features:

        print("CIC features:")
        print(cic_features)

        print("\nUNSW features:")
        print(unsw_features)

        raise ValueError(
            "CIC and UNSW feature columns do not match."
        )

    print(
        f"✓ Both datasets contain "
        f"{len(cic_features)} identical features"
    )

    # --------------------------------------------------------
    # SHOW BEFORE STATISTICS
    # --------------------------------------------------------

    print_header("BEFORE NORMALIZATION")

    before_cic_mean = cic_df.mean()
    before_cic_std = cic_df.std()

    before_unsw_mean = unsw_df.mean()
    before_unsw_std = unsw_df.std()

    print(
        "\n"
        f"{'Feature':35} "
        f"{'CIC mean':>12} "
        f"{'UNSW mean':>12} "
        f"{'CIC std':>12} "
        f"{'UNSW std':>12}"
    )

    print("-" * 90)

    for feature in cic_features:

        print(
            f"{feature:35} "
            f"{before_cic_mean[feature]:12.4f} "
            f"{before_unsw_mean[feature]:12.4f} "
            f"{before_cic_std[feature]:12.4f} "
            f"{before_unsw_std[feature]:12.4f}"
        )

    # --------------------------------------------------------
    # NORMALIZE CIC
    # --------------------------------------------------------

    cic_normalized, cic_scaler = normalize_dataset(
        cic_df,
        "CIC-IDS2017"
    )

    # --------------------------------------------------------
    # NORMALIZE UNSW
    # --------------------------------------------------------

    unsw_normalized, unsw_scaler = normalize_dataset(
        unsw_df,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # VALIDATE NORMALIZED DATA
    # --------------------------------------------------------

    print_header("FINAL NORMALIZATION VALIDATION")

    validate_dataframe(
        cic_normalized,
        "Normalized CIC-IDS2017"
    )

    validate_dataframe(
        unsw_normalized,
        "Normalized UNSW-NB15"
    )

    # --------------------------------------------------------
    # CHECK MEAN / STD
    # --------------------------------------------------------

    print_header("NORMALIZED STATISTICS")

    cic_means = cic_normalized.mean()
    cic_stds = cic_normalized.std()

    unsw_means = unsw_normalized.mean()
    unsw_stds = unsw_normalized.std()

    print(
        "\n"
        f"{'Feature':35} "
        f"{'CIC mean':>10} "
        f"{'UNSW mean':>10} "
        f"{'CIC std':>10} "
        f"{'UNSW std':>10}"
    )

    print("-" * 85)

    for feature in cic_features:

        print(
            f"{feature:35} "
            f"{cic_means[feature]:10.4f} "
            f"{unsw_means[feature]:10.4f} "
            f"{cic_stds[feature]:10.4f} "
            f"{unsw_stds[feature]:10.4f}"
        )

    # --------------------------------------------------------
    # SAVE DATASETS
    # --------------------------------------------------------

    print_header("SAVING NORMALIZED DATASETS")

    save_dataset(
        cic_normalized,
        CIC_OUTPUT
    )

    save_dataset(
        unsw_normalized,
        UNSW_OUTPUT
    )

    # --------------------------------------------------------
    # SAVE METADATA
    # --------------------------------------------------------

    print_header("SAVING NORMALIZATION METADATA")

    metadata = {
        "method": "StandardScaler",
        "normalization_strategy": "dataset_wise",
        "random_state": RANDOM_STATE,

        "description": (
            "CIC-IDS2017 and UNSW-NB15 aligned features were "
            "normalized independently using StandardScaler."
        ),

        "reason": (
            "The aligned datasets originally had substantially "
            "different numerical scales. Dataset-wise normalization "
            "places both domains into a comparable standardized space."
        ),

        "cic": {
            "input": str(CIC_INPUT),
            "output": str(CIC_OUTPUT),
            "rows": int(len(cic_df)),
            "features": int(len(cic_features)),
            "feature_names": cic_features,
            "mean_before": {
                feature: float(before_cic_mean[feature])
                for feature in cic_features
            },
            "std_before": {
                feature: float(before_cic_std[feature])
                for feature in cic_features
            }
        },

        "unsw": {
            "input": str(UNSW_INPUT),
            "output": str(UNSW_OUTPUT),
            "rows": int(len(unsw_df)),
            "features": int(len(unsw_features)),
            "feature_names": unsw_features,
            "mean_before": {
                feature: float(before_unsw_mean[feature])
                for feature in unsw_features
            },
            "std_before": {
                feature: float(before_unsw_std[feature])
                for feature in unsw_features
            }
        }
    }

    with open(
        METADATA_OUTPUT,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    print(
        f"✓ {METADATA_OUTPUT}"
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print_header(
        "CROSS-DATASET NORMALIZATION COMPLETED"
    )

    print(
        f"\nCIC rows       : {len(cic_normalized):,}"
    )

    print(
        f"UNSW rows      : {len(unsw_normalized):,}"
    )

    print(
        f"Aligned features: {len(cic_features)}"
    )

    print("\nGenerated files:")

    print(
        f"✓ {CIC_OUTPUT}"
    )

    print(
        f"✓ {UNSW_OUTPUT}"
    )

    print(
        f"✓ {METADATA_OUTPUT}"
    )

    print("\nNext step:")
    print(
        "Run distribution validation on the normalized datasets."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()