"""
CIC-IDS2017 + UNSW-NB15
CREATE FINAL TRAIN / VALIDATION / TEST SPLITS
FOR CROSS-DATASET TRANSFER LEARNING

Strategy:
    1. Load final selected features.
    2. Load corresponding binary labels.
    3. Create reproducible stratified splits.
    4. Keep CIC and UNSW datasets separate.
    5. Create:
         - CIC train / validation / test
         - UNSW train / validation / test
    6. Save metadata describing the split.

Split ratio:
    Train      : 70%
    Validation : 15%
    Test       : 15%

Random state:
    42
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FINAL_FEATURE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_features"
)

ALIGNED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aligned"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transfer_splits"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "data_splits"
)


# ============================================================
# FILE PATHS
# ============================================================

CIC_X_PATH = FINAL_FEATURE_DIR / "cic_final_X.csv"
UNSW_X_PATH = FINAL_FEATURE_DIR / "unsw_final_X.csv"

CIC_Y_PATH = ALIGNED_DIR / "cic_aligned_y.csv"
UNSW_Y_PATH = ALIGNED_DIR / "unsw_aligned_y.csv"

CIC_TRAIN_X = OUTPUT_DIR / "cic_train_X.csv"
CIC_TRAIN_Y = OUTPUT_DIR / "cic_train_y.csv"

CIC_VAL_X = OUTPUT_DIR / "cic_val_X.csv"
CIC_VAL_Y = OUTPUT_DIR / "cic_val_y.csv"

CIC_TEST_X = OUTPUT_DIR / "cic_test_X.csv"
CIC_TEST_Y = OUTPUT_DIR / "cic_test_y.csv"

UNSW_TRAIN_X = OUTPUT_DIR / "unsw_train_X.csv"
UNSW_TRAIN_Y = OUTPUT_DIR / "unsw_train_y.csv"

UNSW_VAL_X = OUTPUT_DIR / "unsw_val_X.csv"
UNSW_VAL_Y = OUTPUT_DIR / "unsw_val_y.csv"

UNSW_TEST_X = OUTPUT_DIR / "unsw_test_X.csv"
UNSW_TEST_Y = OUTPUT_DIR / "unsw_test_y.csv"

METADATA_PATH = RESULTS_DIR / "transfer_split_metadata.json"


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    print(f"✓ {path}")


def validate_binary_labels(y, dataset_name):
    """
    Convert labels to binary 0/1.

    Handles:
        0 / 1
        Normal / BENIGN
        Attack categories
    """

    y = y.copy()

    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            # Prefer Binary_Label if available
            if "Binary_Label" in y.columns:
                y = y["Binary_Label"]
            elif "label" in y.columns:
                y = y["label"]
            elif "Label" in y.columns:
                y = y["Label"]
            else:
                raise ValueError(
                    f"{dataset_name} label file contains multiple "
                    f"columns and no recognizable target column."
                )
        else:
            y = y.iloc[:, 0]

    y = y.reset_index(drop=True)

    if y.isna().any():
        raise ValueError(
            f"{dataset_name} contains missing labels."
        )

    # Numeric binary labels
    if pd.api.types.is_numeric_dtype(y):

        unique_values = set(y.unique())

        if unique_values.issubset({0, 1}):
            return y.astype(int)

        # Handle numeric strings converted earlier if necessary
        raise ValueError(
            f"{dataset_name} contains unexpected numeric labels: "
            f"{sorted(unique_values)}"
        )

    # Text / categorical labels
    y_text = (
        y.astype(str)
        .str.strip()
        .str.lower()
    )

    normal_values = {
        "normal",
        "benign",
        "0",
        "normal traffic"
    }

    binary_y = (~y_text.isin(normal_values)).astype(int)

    print()
    print(f"{dataset_name} label mapping:")
    print("  Normal / BENIGN -> 0")
    print("  Attack categories -> 1")

    return binary_y


def validate_features(X, dataset_name):
    if X.empty:
        raise ValueError(
            f"{dataset_name} feature dataset is empty."
        )

    if X.isnull().any().any():
        raise ValueError(
            f"{dataset_name} contains missing feature values."
        )

    numeric = X.apply(
        lambda col: pd.api.types.is_numeric_dtype(col)
    )

    if not numeric.all():
        bad_columns = list(
            numeric[~numeric].index
        )

        raise ValueError(
            f"{dataset_name} contains non-numeric features: "
            f"{bad_columns}"
        )

    values = X.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{dataset_name} contains non-finite values."
        )

    print(f"✓ {dataset_name} features are valid")


def create_splits(X, y, dataset_name):
    """
    Create:
        70% train
        15% validation
        15% test

    Stratification is used to preserve the binary class ratio.
    """

    print_header(f"CREATING {dataset_name} SPLITS")

    print(f"Original rows : {len(X):,}")
    print(f"Features      : {X.shape[1]}")

    print()
    print("Original label distribution:")
    print(y.value_counts().sort_index())

    # --------------------------------------------------------
    # First split:
    # 70% train
    # 30% temporary
    # --------------------------------------------------------

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(VALIDATION_SIZE + TEST_SIZE),
        stratify=y,
        random_state=RANDOM_STATE
    )

    # --------------------------------------------------------
    # Second split:
    # Half validation / half test
    # --------------------------------------------------------

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE
    )

    print()
    print("Split sizes:")
    print(f"Train      : {len(X_train):,}")
    print(f"Validation : {len(X_val):,}")
    print(f"Test       : {len(X_test):,}")

    print()
    print("Train label distribution:")
    print(y_train.value_counts().sort_index())

    print()
    print("Validation label distribution:")
    print(y_val.value_counts().sort_index())

    print()
    print("Test label distribution:")
    print(y_test.value_counts().sort_index())

    # Reset indexes
    X_train = X_train.reset_index(drop=True)
    X_val = X_val.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    y_train = y_train.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    )


def save_split(X, y, X_path, y_path):
    X.to_csv(
        X_path,
        index=False
    )

    pd.DataFrame({
        "label": y.astype(int)
    }).to_csv(
        y_path,
        index=False
    )

    print(f"✓ {X_path}")
    print(f"✓ {y_path}")


def split_summary(X, y):
    counts = y.value_counts().sort_index()

    return {
        "rows": int(len(X)),
        "features": int(X.shape[1]),
        "class_0": int(counts.get(0, 0)),
        "class_1": int(counts.get(1, 0))
    }


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    print_header(
        "CIC-IDS2017 + UNSW-NB15\n"
        "FINAL TRAIN / VALIDATION / TEST SPLITS"
    )

    print()
    print("Project root:")
    print(PROJECT_ROOT)

    print()
    print("Final feature directory:")
    print(FINAL_FEATURE_DIR)

    print()
    print("Output directory:")
    print(OUTPUT_DIR)

    print()
    print("Results directory:")
    print(RESULTS_DIR)

    # --------------------------------------------------------
    # CREATE DIRECTORIES
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # CHECK INPUT FILES
    # --------------------------------------------------------

    print_header("CHECKING INPUT FILES")

    check_file(CIC_X_PATH)
    check_file(UNSW_X_PATH)
    check_file(CIC_Y_PATH)
    check_file(UNSW_Y_PATH)

    # --------------------------------------------------------
    # LOAD CIC
    # --------------------------------------------------------

    print_header("LOADING CIC-IDS2017")

    t = time.time()

    cic_X = pd.read_csv(CIC_X_PATH)

    print(f"Rows    : {len(cic_X):,}")
    print(f"Columns : {cic_X.shape[1]}")
    print(f"Load time: {time.time() - t:.2f} seconds")

    # --------------------------------------------------------
    # LOAD UNSW
    # --------------------------------------------------------

    print_header("LOADING UNSW-NB15")

    t = time.time()

    unsw_X = pd.read_csv(UNSW_X_PATH)

    print(f"Rows    : {len(unsw_X):,}")
    print(f"Columns : {unsw_X.shape[1]}")
    print(f"Load time: {time.time() - t:.2f} seconds")

    # --------------------------------------------------------
    # LOAD LABELS
    # --------------------------------------------------------

    print_header("LOADING LABELS")

    cic_y_df = pd.read_csv(CIC_Y_PATH)
    unsw_y_df = pd.read_csv(UNSW_Y_PATH)

    print("CIC label columns:")
    for col in cic_y_df.columns:
        print(f"  - {col}")

    print()
    print("UNSW label columns:")
    for col in unsw_y_df.columns:
        print(f"  - {col}")

    # --------------------------------------------------------
    # PREPARE LABELS
    # --------------------------------------------------------

    print_header("PREPARING BINARY LABELS")

    cic_y = validate_binary_labels(
        cic_y_df,
        "CIC-IDS2017"
    )

    unsw_y = validate_binary_labels(
        unsw_y_df,
        "UNSW-NB15"
    )

    print()
    print("CIC distribution:")
    print(cic_y.value_counts().sort_index())

    print()
    print("UNSW distribution:")
    print(unsw_y.value_counts().sort_index())

    # --------------------------------------------------------
    # DATASET VALIDATION
    # --------------------------------------------------------

    print_header("DATASET VALIDATION")

    if len(cic_X) != len(cic_y):
        raise ValueError(
            "CIC X/y lengths do not match."
        )

    if len(unsw_X) != len(unsw_y):
        raise ValueError(
            "UNSW X/y lengths do not match."
        )

    print("✓ CIC X/y lengths match")
    print("✓ UNSW X/y lengths match")

    # Feature columns must match
    if list(cic_X.columns) != list(unsw_X.columns):

        raise ValueError(
            "CIC and UNSW final feature columns do not match."
        )

    print(
        f"✓ Both datasets contain "
        f"{len(cic_X.columns)} identical features"
    )

    validate_features(
        cic_X,
        "CIC-IDS2017"
    )

    validate_features(
        unsw_X,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # CREATE SPLITS
    # --------------------------------------------------------

    (
        cic_train_X,
        cic_train_y,
        cic_val_X,
        cic_val_y,
        cic_test_X,
        cic_test_y
    ) = create_splits(
        cic_X,
        cic_y,
        "CIC-IDS2017"
    )

    (
        unsw_train_X,
        unsw_train_y,
        unsw_val_X,
        unsw_val_y,
        unsw_test_X,
        unsw_test_y
    ) = create_splits(
        unsw_X,
        unsw_y,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # SAVE CIC
    # --------------------------------------------------------

    print_header("SAVING CIC-IDS2017 SPLITS")

    save_split(
        cic_train_X,
        cic_train_y,
        CIC_TRAIN_X,
        CIC_TRAIN_Y
    )

    save_split(
        cic_val_X,
        cic_val_y,
        CIC_VAL_X,
        CIC_VAL_Y
    )

    save_split(
        cic_test_X,
        cic_test_y,
        CIC_TEST_X,
        CIC_TEST_Y
    )

    # --------------------------------------------------------
    # SAVE UNSW
    # --------------------------------------------------------

    print_header("SAVING UNSW-NB15 SPLITS")

    save_split(
        unsw_train_X,
        unsw_train_y,
        UNSW_TRAIN_X,
        UNSW_TRAIN_Y
    )

    save_split(
        unsw_val_X,
        unsw_val_y,
        UNSW_VAL_X,
        UNSW_VAL_Y
    )

    save_split(
        unsw_test_X,
        unsw_test_y,
        UNSW_TEST_X,
        UNSW_TEST_Y
    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    print_header("FINAL SPLIT VALIDATION")

    # Check total rows
    cic_total = (
        len(cic_train_X)
        + len(cic_val_X)
        + len(cic_test_X)
    )

    unsw_total = (
        len(unsw_train_X)
        + len(unsw_val_X)
        + len(unsw_test_X)
    )

    if cic_total != len(cic_X):
        raise ValueError(
            "CIC split row counts do not add up."
        )

    if unsw_total != len(unsw_X):
        raise ValueError(
            "UNSW split row counts do not add up."
        )

    print("✓ CIC split row counts are correct")
    print("✓ UNSW split row counts are correct")

    # Check feature consistency
    expected_columns = list(cic_X.columns)

    for name, df in [
        ("CIC train", cic_train_X),
        ("CIC validation", cic_val_X),
        ("CIC test", cic_test_X),
        ("UNSW train", unsw_train_X),
        ("UNSW validation", unsw_val_X),
        ("UNSW test", unsw_test_X),
    ]:

        if list(df.columns) != expected_columns:
            raise ValueError(
                f"{name} feature columns do not match."
            )

    print("✓ All split feature columns match")

    # Check finite values
    for name, df in [
        ("CIC train", cic_train_X),
        ("CIC validation", cic_val_X),
        ("CIC test", cic_test_X),
        ("UNSW train", unsw_train_X),
        ("UNSW validation", unsw_val_X),
        ("UNSW test", unsw_test_X),
    ]:

        if not np.isfinite(
            df.to_numpy(dtype=np.float64)
        ).all():

            raise ValueError(
                f"{name} contains non-finite values."
            )

    print("✓ All split feature values are finite")

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    print_header("SAVING SPLIT METADATA")

    metadata = {
        "project": "CIC-IDS2017 + UNSW-NB15",
        "purpose": "Cross-dataset transfer learning",
        "random_state": RANDOM_STATE,

        "split_ratios": {
            "train": TRAIN_SIZE,
            "validation": VALIDATION_SIZE,
            "test": TEST_SIZE
        },

        "stratified": True,

        "feature_count": len(cic_X.columns),

        "features": list(cic_X.columns),

        "datasets": {
            "CIC-IDS2017": {
                "original_rows": len(cic_X),
                "train": split_summary(
                    cic_train_X,
                    cic_train_y
                ),
                "validation": split_summary(
                    cic_val_X,
                    cic_val_y
                ),
                "test": split_summary(
                    cic_test_X,
                    cic_test_y
                )
            },

            "UNSW-NB15": {
                "original_rows": len(unsw_X),
                "train": split_summary(
                    unsw_train_X,
                    unsw_train_y
                ),
                "validation": split_summary(
                    unsw_val_X,
                    unsw_val_y
                ),
                "test": split_summary(
                    unsw_test_X,
                    unsw_test_y
                )
            }
        },

        "files": {
            "CIC": {
                "train_X": str(CIC_TRAIN_X),
                "train_y": str(CIC_TRAIN_Y),
                "validation_X": str(CIC_VAL_X),
                "validation_y": str(CIC_VAL_Y),
                "test_X": str(CIC_TEST_X),
                "test_y": str(CIC_TEST_Y)
            },

            "UNSW": {
                "train_X": str(UNSW_TRAIN_X),
                "train_y": str(UNSW_TRAIN_Y),
                "validation_X": str(UNSW_VAL_X),
                "validation_y": str(UNSW_VAL_Y),
                "test_X": str(UNSW_TEST_X),
                "test_y": str(UNSW_TEST_Y)
            }
        }
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    print(f"✓ {METADATA_PATH}")

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    elapsed = time.time() - start_time

    print_header(
        "TRANSFER LEARNING SPLIT CREATION COMPLETED"
    )

    print()
    print(f"Feature count : {len(cic_X.columns)}")

    print()
    print("CIC-IDS2017:")
    print(f"  Train      : {len(cic_train_X):,}")
    print(f"  Validation : {len(cic_val_X):,}")
    print(f"  Test       : {len(cic_test_X):,}")

    print()
    print("UNSW-NB15:")
    print(f"  Train      : {len(unsw_train_X):,}")
    print(f"  Validation : {len(unsw_val_X):,}")
    print(f"  Test       : {len(unsw_test_X):,}")

    print()
    print("Generated files:")
    print(f"✓ {CIC_TRAIN_X}")
    print(f"✓ {CIC_TRAIN_Y}")
    print(f"✓ {CIC_VAL_X}")
    print(f"✓ {CIC_VAL_Y}")
    print(f"✓ {CIC_TEST_X}")
    print(f"✓ {CIC_TEST_Y}")

    print(f"✓ {UNSW_TRAIN_X}")
    print(f"✓ {UNSW_TRAIN_Y}")
    print(f"✓ {UNSW_VAL_X}")
    print(f"✓ {UNSW_VAL_Y}")
    print(f"✓ {UNSW_TEST_X}")
    print(f"✓ {UNSW_TEST_Y}")

    print(f"✓ {METADATA_PATH}")

    print()
    print(f"Total execution time: {elapsed:.2f} seconds")

    print()
    print("NEXT STEP:")
    print(
        "Run cross-dataset leakage and split validation "
        "before starting model training."
    )


if __name__ == "__main__":
    main()