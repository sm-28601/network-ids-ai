"""
CIC-IDS2017 + UNSW-NB15
LEAKAGE-FREE TRAIN / VALIDATION / TEST SPLITS

Purpose:
    1. Load final selected features.
    2. Load corresponding labels.
    3. Remove exact duplicate feature rows BEFORE splitting.
    4. Create stratified train/validation/test splits.
    5. Ensure no duplicate feature rows exist across splits.
    6. Validate row counts, labels, features and leakage.
    7. Save leakage-free datasets and metadata.

Output:
    data/processed/leakage_free_transfer_splits/

    CIC:
        cic_train_X.csv
        cic_train_y.csv
        cic_val_X.csv
        cic_val_y.csv
        cic_test_X.csv
        cic_test_y.csv

    UNSW:
        unsw_train_X.csv
        unsw_train_y.csv
        unsw_val_X.csv
        unsw_val_y.csv
        unsw_test_X.csv
        unsw_test_y.csv

    Metadata:
        results/data_splits/
            leakage_free_split_metadata.json
"""

import os
import json
import time
import hashlib

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split


# ======================================================================
# CONFIGURATION
# ======================================================================

RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

FINAL_FEATURE_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "final_features"
)

LABEL_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "aligned"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "leakage_free_transfer_splits"
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "data_splits"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ======================================================================
# FILE PATHS
# ======================================================================

FILES = {
    "cic": {
        "X": os.path.join(
            FINAL_FEATURE_DIR,
            "cic_final_X.csv"
        ),
        "y": os.path.join(
            LABEL_DIR,
            "cic_aligned_y.csv"
        ),
    },

    "unsw": {
        "X": os.path.join(
            FINAL_FEATURE_DIR,
            "unsw_final_X.csv"
        ),
        "y": os.path.join(
            LABEL_DIR,
            "unsw_aligned_y.csv"
        ),
    }
}


# ======================================================================
# HELPER FUNCTIONS
# ======================================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def check_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    print(f"✓ {path}")


def load_csv(path, description):
    print(f"\nLoading {description}:")
    print(path)

    start = time.time()

    df = pd.read_csv(path)

    elapsed = time.time() - start

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")
    print(f"Load time: {elapsed:.2f} seconds")

    return df


def prepare_binary_labels(y_df, dataset_name):
    """
    Convert labels into binary:

        Normal / BENIGN -> 0
        Attack          -> 1
    """

    print()
    print(f"{dataset_name} label preparation")

    if y_df.shape[1] == 0:
        raise ValueError(
            f"{dataset_name} label file contains no columns."
        )

    print("Available label columns:")
    for col in y_df.columns:
        print(f"  - {col}")

    # Prefer an existing binary label if available.
    preferred_columns = [
        "Binary_Label",
        "binary_label",
        "label",
        "Label",
        "attack_cat"
    ]

    target_column = None

    for col in preferred_columns:
        if col in y_df.columns:
            target_column = col
            break

    if target_column is None:
        target_column = y_df.columns[0]

    print(f"\nUsing label column: {target_column}")

    raw = y_df[target_column]

    # --------------------------------------------------------------
    # Numeric labels
    # --------------------------------------------------------------

    if pd.api.types.is_numeric_dtype(raw):

        numeric = pd.to_numeric(
            raw,
            errors="coerce"
        )

        if numeric.isna().any():
            raise ValueError(
                f"{dataset_name} contains invalid numeric labels."
            )

        unique_values = sorted(
            numeric.dropna().unique().tolist()
        )

        print(f"Detected numeric labels: {unique_values}")

        if set(unique_values).issubset({0, 1}):
            y = numeric.astype(np.int8)

        else:
            # Convention:
            # 0 = normal
            # non-zero = attack
            y = (
                numeric != 0
            ).astype(np.int8)

    # --------------------------------------------------------------
    # Categorical labels
    # --------------------------------------------------------------

    else:

        print("Detected categorical/text labels.")

        values = raw.astype(str).str.strip().str.lower()

        normal_values = {
            "normal",
            "benign",
            "0",
            "normal traffic",
            "normal_traffic"
        }

        y = values.apply(
            lambda x: 0
            if x in normal_values
            else 1
        ).astype(np.int8)

    if y.isna().any():
        raise ValueError(
            f"{dataset_name} contains missing labels."
        )

    print("\nFinal binary label distribution:")

    print(
        y.value_counts()
         .sort_index()
    )

    print("\nLabel mapping:")
    print("  Normal / BENIGN -> 0")
    print("  Attack categories -> 1")

    return y.reset_index(drop=True)


def validate_dataset(X, y, dataset_name):
    print()
    print(f"Validating {dataset_name}")

    if len(X) != len(y):
        raise ValueError(
            f"{dataset_name}: X/y row count mismatch."
        )

    print(
        f"Rows    : {len(X):,}"
    )

    print(
        f"Features: {len(X.columns)}"
    )

    if X.isnull().any().any():
        raise ValueError(
            f"{dataset_name} contains missing feature values."
        )

    if not np.isfinite(
        X.to_numpy(dtype=np.float64)
    ).all():

        raise ValueError(
            f"{dataset_name} contains non-finite values."
        )

    if not set(
        y.unique()
    ).issubset({0, 1}):

        raise ValueError(
            f"{dataset_name} labels are not binary."
        )

    print(
        "✓ X/y lengths match"
    )

    print(
        "✓ No missing values"
    )

    print(
        "✓ All feature values are finite"
    )

    print(
        "✓ Labels are binary"
    )


def remove_duplicate_rows(X, y, dataset_name):
    """
    Remove exact duplicate feature rows.

    IMPORTANT:
        The first occurrence of a feature row is retained.

    This operation is performed BEFORE train/validation/test
    splitting, preventing identical rows from being distributed
    across different splits.
    """

    print_header(
        f"REMOVING EXACT DUPLICATE ROWS - {dataset_name}"
    )

    original_rows = len(X)

    # Combine X and y only for aligned duplicate handling.
    combined = X.copy()
    combined["__target__"] = y.to_numpy()

    duplicate_mask = combined.duplicated(
        subset=X.columns,
        keep="first"
    )

    duplicate_count = int(
        duplicate_mask.sum()
    )

    print(
        f"Original rows          : {original_rows:,}"
    )

    print(
        f"Duplicate feature rows : {duplicate_count:,}"
    )

    unique_rows = original_rows - duplicate_count

    print(
        f"Unique rows            : {unique_rows:,}"
    )

    if duplicate_count > 0:

        print(
            "\nRemoving duplicates..."
        )

        combined = combined.loc[
            ~duplicate_mask
        ].reset_index(drop=True)

    else:

        print(
            "\n✓ No duplicate feature rows found."
        )

    X_clean = combined[
        X.columns
    ].copy()

    y_clean = combined[
        "__target__"
    ].astype(np.int8).copy()

    y_clean = y_clean.reset_index(drop=True)

    # Final duplicate check.
    remaining_duplicates = int(
        X_clean.duplicated(
            keep=False
        ).sum()
    )

    if remaining_duplicates != 0:
        raise RuntimeError(
            f"{dataset_name}: duplicate removal failed. "
            f"{remaining_duplicates} duplicate rows remain."
        )

    print(
        "✓ No duplicate feature rows remain"
    )

    return (
        X_clean,
        y_clean,
        duplicate_count
    )


def create_stratified_splits(X, y, dataset_name):
    """
    Create:
        70% train
        15% validation
        15% test

    Stratification preserves the class ratio.
    """

    print_header(
        f"CREATING LEAKAGE-FREE SPLITS - {dataset_name}"
    )

    print(
        f"Total unique rows : {len(X):,}"
    )

    print(
        f"Features           : {len(X.columns)}"
    )

    print()
    print("Split ratios:")
    print(f"Train      : {TRAIN_RATIO:.2f}")
    print(f"Validation : {VAL_RATIO:.2f}")
    print(f"Test       : {TEST_RATIO:.2f}")

    # --------------------------------------------------------------
    # First split:
    # Train = 70%
    # Temporary = 30%
    # --------------------------------------------------------------

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE,
        stratify=y
    )

    # --------------------------------------------------------------
    # Second split:
    # Validation = 15%
    # Test = 15%
    #
    # Since temp is 30%, split it 50/50.
    # --------------------------------------------------------------

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    # Reset indices.
    X_train = X_train.reset_index(drop=True)
    X_val = X_val.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    y_train = y_train.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    print()
    print("Split sizes:")

    print(
        f"Train      : {len(X_train):,}"
    )

    print(
        f"Validation : {len(X_val):,}"
    )

    print(
        f"Test       : {len(X_test):,}"
    )

    # --------------------------------------------------------------
    # Label distributions
    # --------------------------------------------------------------

    print()
    print("Train label distribution:")
    print(
        y_train.value_counts()
        .sort_index()
    )

    print()
    print("Validation label distribution:")
    print(
        y_val.value_counts()
        .sort_index()
    )

    print()
    print("Test label distribution:")
    print(
        y_test.value_counts()
        .sort_index()
    )

    return {
        "train_X": X_train,
        "train_y": y_train,
        "val_X": X_val,
        "val_y": y_val,
        "test_X": X_test,
        "test_y": y_test
    }


def check_cross_split_duplicates(
    splits,
    dataset_name
):
    """
    Verify that no exact feature rows exist in multiple splits.

    Uses pandas duplicated checks after concatenating
    split identifiers.
    """

    print_header(
        f"FINAL CROSS-SPLIT LEAKAGE CHECK - {dataset_name}"
    )

    train_X = splits["train_X"]
    val_X = splits["val_X"]
    test_X = splits["test_X"]

    # --------------------------------------------------------------
    # Use row hashes for memory-efficient comparison.
    # --------------------------------------------------------------

    def row_hashes(df):

        return pd.util.hash_pandas_object(
            df,
            index=False
        )

    train_hash = set(
        row_hashes(train_X).tolist()
    )

    val_hash = set(
        row_hashes(val_X).tolist()
    )

    test_hash = set(
        row_hashes(test_X).tolist()
    )

    train_val = len(
        train_hash.intersection(val_hash)
    )

    train_test = len(
        train_hash.intersection(test_hash)
    )

    val_test = len(
        val_hash.intersection(test_hash)
    )

    print(
        f"Train ↔ Validation overlap : {train_val:,}"
    )

    print(
        f"Train ↔ Test overlap       : {train_test:,}"
    )

    print(
        f"Validation ↔ Test overlap  : {val_test:,}"
    )

    total_overlap = (
        train_val
        + train_test
        + val_test
    )

    if total_overlap != 0:

        raise RuntimeError(
            f"{dataset_name}: leakage detected! "
            f"{total_overlap:,} cross-split duplicate hashes."
        )

    print(
        "\n✓ ZERO cross-split duplicate rows detected"
    )

    return {
        "train_validation": train_val,
        "train_test": train_test,
        "validation_test": val_test,
        "total": total_overlap
    }


def save_split_files(
    splits,
    dataset_prefix
):
    print_header(
        f"SAVING {dataset_prefix.upper()} LEAKAGE-FREE SPLITS"
    )

    file_map = {
        "train_X": f"{dataset_prefix}_train_X.csv",
        "train_y": f"{dataset_prefix}_train_y.csv",
        "val_X": f"{dataset_prefix}_val_X.csv",
        "val_y": f"{dataset_prefix}_val_y.csv",
        "test_X": f"{dataset_prefix}_test_X.csv",
        "test_y": f"{dataset_prefix}_test_y.csv",
    }

    saved = {}

    for key, filename in file_map.items():

        path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        print(
            f"Saving:\n{path}"
        )

        splits[key].to_csv(
            path,
            index=False
        )

        print("✓ Saved")

        saved[key] = path

    return saved


def calculate_distribution(y):
    counts = (
        y.value_counts()
        .sort_index()
    )

    total = len(y)

    result = {}

    for label in [0, 1]:

        count = int(
            counts.get(label, 0)
        )

        ratio = (
            count / total
            if total > 0
            else 0
        )

        result[str(label)] = {
            "count": count,
            "percentage": round(
                ratio * 100,
                4
            )
        }

    return result


def validate_final_splits(
    splits,
    dataset_name
):
    print_header(
        f"FINAL SPLIT VALIDATION - {dataset_name}"
    )

    expected_columns = list(
        splits["train_X"].columns
    )

    for split_name in [
        "train",
        "val",
        "test"
    ]:

        X = splits[
            f"{split_name}_X"
        ]

        y = splits[
            f"{split_name}_y"
        ]

        # Row count.
        if len(X) != len(y):
            raise ValueError(
                f"{dataset_name} {split_name}: "
                "X/y mismatch."
            )

        # Columns.
        if list(X.columns) != expected_columns:
            raise ValueError(
                f"{dataset_name} {split_name}: "
                "feature columns mismatch."
            )

        # Numeric.
        if not all(
            pd.api.types.is_numeric_dtype(
                X[col]
            )
            for col in X.columns
        ):
            raise ValueError(
                f"{dataset_name} {split_name}: "
                "non-numeric feature detected."
            )

        # Finite.
        if not np.isfinite(
            X.to_numpy(
                dtype=np.float64
            )
        ).all():
            raise ValueError(
                f"{dataset_name} {split_name}: "
                "non-finite values detected."
            )

        # Labels.
        if not set(
            y.unique()
        ).issubset({0, 1}):
            raise ValueError(
                f"{dataset_name} {split_name}: "
                "invalid labels."
            )

        print(
            f"✓ {split_name:10s} "
            f"X={len(X):,} "
            f"y={len(y):,}"
        )

    total_rows = sum(
        len(splits[f"{split}_X"])
        for split in [
            "train",
            "val",
            "test"
        ]
    )

    print(
        f"\nTotal reconstructed rows: "
        f"{total_rows:,}"
    )

    print(
        "✓ All final split validations passed"
    )


# ======================================================================
# MAIN
# ======================================================================

def main():

    total_start = time.time()

    print_header(
        "CIC-IDS2017 + UNSW-NB15\n"
        "LEAKAGE-FREE TRANSFER LEARNING SPLITS"
    )

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nInput directory:")
    print(FINAL_FEATURE_DIR)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nResults directory:")
    print(RESULTS_DIR)

    # ==================================================================
    # CHECK INPUT FILES
    # ==================================================================

    print_header(
        "CHECKING INPUT FILES"
    )

    for dataset in ["cic", "unsw"]:

        check_file(
            FILES[dataset]["X"]
        )

        check_file(
            FILES[dataset]["y"]
        )

    # ==================================================================
    # LOAD DATA
    # ==================================================================

    print_header(
        "LOADING DATASETS"
    )

    datasets = {}

    for dataset in ["cic", "unsw"]:

        X = load_csv(
            FILES[dataset]["X"],
            f"{dataset.upper()} features"
        )

        y_df = load_csv(
            FILES[dataset]["y"],
            f"{dataset.upper()} labels"
        )

        y = prepare_binary_labels(
            y_df,
            dataset.upper()
        )

        validate_dataset(
            X,
            y,
            dataset.upper()
        )

        datasets[dataset] = {
            "X": X,
            "y": y
        }

    # ==================================================================
    # CHECK FEATURE ALIGNMENT
    # ==================================================================

    print_header(
        "CHECKING FEATURE ALIGNMENT"
    )

    cic_columns = list(
        datasets["cic"]["X"].columns
    )

    unsw_columns = list(
        datasets["unsw"]["X"].columns
    )

    print("CIC features:")

    for i, feature in enumerate(
        cic_columns,
        start=1
    ):
        print(
            f"{i:2d}. {feature}"
        )

    if cic_columns != unsw_columns:

        raise ValueError(
            "CIC and UNSW feature columns do not match."
        )

    print(
        f"\n✓ Both datasets contain "
        f"{len(cic_columns)} identical features"
    )

    # ==================================================================
    # REMOVE DUPLICATES
    # ==================================================================

    duplicate_statistics = {}

    for dataset in ["cic", "unsw"]:

        X_clean, y_clean, duplicate_count = (
            remove_duplicate_rows(
                datasets[dataset]["X"],
                datasets[dataset]["y"],
                dataset.upper()
            )
        )

        datasets[dataset]["X"] = X_clean
        datasets[dataset]["y"] = y_clean

        duplicate_statistics[dataset] = {
            "original_rows": int(
                len(
                    datasets[dataset]["X"]
                )
                + duplicate_count
            ),
            "duplicates_removed": int(
                duplicate_count
            ),
            "unique_rows": int(
                len(
                    datasets[dataset]["X"]
                )
            )
        }

    # ==================================================================
    # CREATE SPLITS
    # ==================================================================

    all_splits = {}
    saved_files = {}
    leakage_results = {}
    final_statistics = {}

    for dataset in ["cic", "unsw"]:

        X = datasets[dataset]["X"]
        y = datasets[dataset]["y"]

        splits = create_stratified_splits(
            X,
            y,
            dataset.upper()
        )

        validate_final_splits(
            splits,
            dataset.upper()
        )

        leakage = check_cross_split_duplicates(
            splits,
            dataset.upper()
        )

        saved = save_split_files(
            splits,
            dataset
        )

        all_splits[dataset] = splits
        saved_files[dataset] = saved
        leakage_results[dataset] = leakage

        final_statistics[dataset] = {
            "unique_rows": int(len(X)),
            "features": int(len(X.columns)),

            "train_rows": int(
                len(splits["train_X"])
            ),

            "validation_rows": int(
                len(splits["val_X"])
            ),

            "test_rows": int(
                len(splits["test_X"])
            ),

            "train_distribution":
                calculate_distribution(
                    splits["train_y"]
                ),

            "validation_distribution":
                calculate_distribution(
                    splits["val_y"]
                ),

            "test_distribution":
                calculate_distribution(
                    splits["test_y"]
                )
        }

    # ==================================================================
    # CROSS-DATASET OVERLAP
    # ==================================================================

    print_header(
        "CROSS-DATASET TRAINING OVERLAP CHECK"
    )

    cic_train = all_splits[
        "cic"
    ]["train_X"]

    unsw_train = all_splits[
        "unsw"
    ]["train_X"]

    cic_hashes = set(
        pd.util.hash_pandas_object(
            cic_train,
            index=False
        ).tolist()
    )

    unsw_hashes = set(
        pd.util.hash_pandas_object(
            unsw_train,
            index=False
        ).tolist()
    )

    cross_dataset_overlap = len(
        cic_hashes.intersection(
            unsw_hashes
        )
    )

    print(
        f"CIC train ↔ UNSW train overlap: "
        f"{cross_dataset_overlap:,}"
    )

    if cross_dataset_overlap != 0:

        print(
            "⚠ WARNING: cross-dataset "
            "duplicate feature rows detected."
        )

    else:

        print(
            "✓ No exact duplicate rows "
            "between CIC and UNSW training datasets"
        )

    # ==================================================================
    # SAVE METADATA
    # ==================================================================

    print_header(
        "SAVING SPLIT METADATA"
    )

    metadata = {

        "project": (
            "CIC-IDS2017 + UNSW-NB15 "
            "Cross-Dataset Transfer Learning"
        ),

        "random_state": RANDOM_STATE,

        "split_ratios": {
            "train": TRAIN_RATIO,
            "validation": VAL_RATIO,
            "test": TEST_RATIO
        },

        "feature_count": len(
            cic_columns
        ),

        "features": cic_columns,

        "duplicate_removal": (
            "Exact duplicate feature rows "
            "were removed before splitting."
        ),

        "duplicate_statistics":
            duplicate_statistics,

        "datasets":
            final_statistics,

        "within_dataset_leakage":
            leakage_results,

        "cross_dataset_training_overlap": (
            int(cross_dataset_overlap)
        ),

        "saved_files":
            saved_files
    }

    metadata_path = os.path.join(
        RESULTS_DIR,
        "leakage_free_split_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    print(
        f"✓ {metadata_path}"
    )

    # ==================================================================
    # FINAL SUMMARY
    # ==================================================================

    elapsed = time.time() - total_start

    print_header(
        "LEAKAGE-FREE TRANSFER SPLIT CREATION COMPLETED"
    )

    print(
        f"\nFeature count: {len(cic_columns)}"
    )

    for dataset in ["cic", "unsw"]:

        stats = final_statistics[
            dataset
        ]

        duplicates = duplicate_statistics[
            dataset
        ]["duplicates_removed"]

        print()
        print(
            f"{dataset.upper()}:"
        )

        print(
            f"  Original rows     : "
            f"{duplicate_statistics[dataset]['original_rows']:,}"
        )

        print(
            f"  Duplicates removed: "
            f"{duplicates:,}"
        )

        print(
            f"  Unique rows       : "
            f"{stats['unique_rows']:,}"
        )

        print(
            f"  Train             : "
            f"{stats['train_rows']:,}"
        )

        print(
            f"  Validation        : "
            f"{stats['validation_rows']:,}"
        )

        print(
            f"  Test              : "
            f"{stats['test_rows']:,}"
        )

        print(
            f"  Cross-split overlap: "
            f"{leakage_results[dataset]['total']:,}"
        )

    print()
    print(
        f"Cross-dataset train overlap: "
        f"{cross_dataset_overlap:,}"
    )

    print()
    print(
        "Generated directory:"
    )

    print(
        OUTPUT_DIR
    )

    print()
    print(
        "Generated metadata:"
    )

    print(
        metadata_path
    )

    print()
    print(
        f"Total execution time: "
        f"{elapsed:.2f} seconds"
    )

    print()
    print(
        "NEXT STEP:"
    )

    print(
        "Run validate_transfer_splits.py "
        "on the leakage-free splits."
    )


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()