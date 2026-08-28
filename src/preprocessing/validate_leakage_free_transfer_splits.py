"""
CIC-IDS2017 + UNSW-NB15
LEAKAGE-FREE TRANSFER SPLIT VALIDATION

Validates:
1. Required split files
2. Feature structure
3. Numeric and finite values
4. Binary labels
5. X/y row alignment
6. Label distributions
7. Split ratios
8. Within-dataset cross-split leakage
9. Cross-dataset training overlap
10. Final validation report

Run:
    python src/preprocessing/validate_leakage_free_transfer_splits.py
"""

from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "leakage_free_transfer_splits"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "data_splits"
)

REPORT_FILE = (
    RESULTS_DIR
    / "leakage_free_split_validation_report.json"
)

EXPECTED_TRAIN_RATIO = 0.70
EXPECTED_VAL_RATIO = 0.15
EXPECTED_TEST_RATIO = 0.15

RATIO_TOLERANCE = 0.001


# ============================================================
# FILE DEFINITIONS
# ============================================================

FILES = {
    "cic": {
        "train_X": SPLIT_DIR / "cic_train_X.csv",
        "train_y": SPLIT_DIR / "cic_train_y.csv",
        "val_X": SPLIT_DIR / "cic_val_X.csv",
        "val_y": SPLIT_DIR / "cic_val_y.csv",
        "test_X": SPLIT_DIR / "cic_test_X.csv",
        "test_y": SPLIT_DIR / "cic_test_y.csv",
    },
    "unsw": {
        "train_X": SPLIT_DIR / "unsw_train_X.csv",
        "train_y": SPLIT_DIR / "unsw_train_y.csv",
        "val_X": SPLIT_DIR / "unsw_val_X.csv",
        "val_y": SPLIT_DIR / "unsw_val_y.csv",
        "test_X": SPLIT_DIR / "unsw_test_X.csv",
        "test_y": SPLIT_DIR / "unsw_test_y.csv",
    },
}


# ============================================================
# PRINT HELPERS
# ============================================================

def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_section(title):
    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)


# ============================================================
# FILE CHECK
# ============================================================

def check_input_files():
    print_section("CHECKING INPUT FILES")

    missing = []

    for dataset, files in FILES.items():
        for name, path in files.items():
            if path.exists():
                print(f"✓ {path}")
            else:
                print(f"✗ MISSING: {path}")
                missing.append(str(path))

    if missing:
        raise FileNotFoundError(
            "Required split files are missing:\n"
            + "\n".join(missing)
        )


# ============================================================
# LOAD DATA
# ============================================================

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


def load_dataset(dataset_name):
    files = FILES[dataset_name]

    prefix = (
        "CIC-IDS2017"
        if dataset_name == "cic"
        else "UNSW-NB15"
    )

    print_section(f"LOADING {prefix.upper()} SPLITS")

    data = {}

    data["train_X"] = load_csv(
        files["train_X"],
        f"{prefix} train features"
    )

    data["train_y"] = load_csv(
        files["train_y"],
        f"{prefix} train labels"
    )

    data["val_X"] = load_csv(
        files["val_X"],
        f"{prefix} val features"
    )

    data["val_y"] = load_csv(
        files["val_y"],
        f"{prefix} val labels"
    )

    data["test_X"] = load_csv(
        files["test_X"],
        f"{prefix} test features"
    )

    data["test_y"] = load_csv(
        files["test_y"],
        f"{prefix} test labels"
    )

    return data


# ============================================================
# FEATURE VALIDATION
# ============================================================

def validate_feature_structure(cic, unsw):
    print_section("FEATURE STRUCTURE VALIDATION")

    cic_features = list(cic["train_X"].columns)
    unsw_features = list(unsw["train_X"].columns)

    print("\nCIC-IDS2017 features:")

    for i, feature in enumerate(cic_features, start=1):
        print(f"{i:2d}. {feature}")

    if list(cic["val_X"].columns) != cic_features:
        raise ValueError(
            "CIC validation feature columns do not match train."
        )

    if list(cic["test_X"].columns) != cic_features:
        raise ValueError(
            "CIC test feature columns do not match train."
        )

    print("✓ All CIC-IDS2017 split feature columns match")

    print("\nUNSW-NB15 features:")

    for i, feature in enumerate(unsw_features, start=1):
        print(f"{i:2d}. {feature}")

    if list(unsw["val_X"].columns) != unsw_features:
        raise ValueError(
            "UNSW validation feature columns do not match train."
        )

    if list(unsw["test_X"].columns) != unsw_features:
        raise ValueError(
            "UNSW test feature columns do not match train."
        )

    print("✓ All UNSW-NB15 split feature columns match")

    if cic_features != unsw_features:
        raise ValueError(
            "CIC and UNSW feature columns do not match."
        )

    print("✓ CIC and UNSW feature columns match")
    print(f"✓ Feature count: {len(cic_features)}")

    return cic_features


# ============================================================
# NUMERIC VALIDATION
# ============================================================

def validate_numeric_data(dataset, dataset_name):
    for split in ["train", "val", "test"]:

        X = dataset[f"{split}_X"]

        # Convertibility check
        for column in X.columns:
            if not pd.api.types.is_numeric_dtype(X[column]):
                raise ValueError(
                    f"{dataset_name} {split} feature "
                    f"{column} is not numeric."
                )

        # Missing values
        missing = X.isna().sum().sum()

        if missing != 0:
            raise ValueError(
                f"{dataset_name} {split} contains "
                f"{missing} missing values."
            )

        # Finite values
        values = X.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(
                f"{dataset_name} {split} contains "
                "non-finite values."
            )

        print(
            f"✓ {dataset_name} {split} "
            "contains only finite numeric values"
        )


# ============================================================
# LABEL VALIDATION
# ============================================================

def validate_labels(dataset, dataset_name):
    for split in ["train", "val", "test"]:

        y = dataset[f"{split}_y"]

        if len(y.columns) != 1:
            raise ValueError(
                f"{dataset_name} {split} labels should "
                "contain exactly one column."
            )

        label_series = y.iloc[:, 0]

        if label_series.isna().any():
            raise ValueError(
                f"{dataset_name} {split} contains missing labels."
            )

        # Numeric conversion
        try:
            numeric_labels = pd.to_numeric(
                label_series,
                errors="raise"
            )
        except Exception as exc:
            raise ValueError(
                f"{dataset_name} {split} labels are not numeric."
            ) from exc

        classes = sorted(
            numeric_labels.astype(int).unique().tolist()
        )

        if not set(classes).issubset({0, 1}):
            raise ValueError(
                f"{dataset_name} {split} contains invalid "
                f"classes: {classes}"
            )

        if len(classes) != 2:
            raise ValueError(
                f"{dataset_name} {split} must contain "
                f"both classes 0 and 1."
            )

        print(
            f"✓ {dataset_name} {split}: "
            f"{len(label_series):,} labels | classes={classes}"
        )


# ============================================================
# ROW COUNT VALIDATION
# ============================================================

def validate_row_counts(dataset, dataset_name):
    for split in ["train", "val", "test"]:

        X = dataset[f"{split}_X"]
        y = dataset[f"{split}_y"]

        if len(X) != len(y):
            raise ValueError(
                f"{dataset_name} {split}: "
                f"X={len(X):,}, y={len(y):,}"
            )

        print(
            f"✓ {dataset_name:<15} "
            f"{split:<5} "
            f"X={len(X):,} y={len(y):,}"
        )


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

def label_distribution(dataset, dataset_name):
    print(f"\n{dataset_name}")

    result = {}

    for split in ["train", "val", "test"]:

        y = dataset[f"{split}_y"].iloc[:, 0]

        counts = y.value_counts().sort_index()
        total = len(y)

        result[split] = {}

        print(f"\n{split.capitalize()}")

        for label in [0, 1]:

            count = int(counts.get(label, 0))
            percentage = (
                count / total * 100
                if total > 0
                else 0
            )

            result[split][str(label)] = {
                "count": count,
                "percentage": percentage,
            }

            print(
                f"  Label {label}: "
                f"{count:,} "
                f"({percentage:.2f}%)"
            )

    return result


# ============================================================
# SPLIT RATIO VALIDATION
# ============================================================

def validate_split_ratios(dataset, dataset_name):
    print(f"\n{dataset_name}")

    total = (
        len(dataset["train_X"])
        + len(dataset["val_X"])
        + len(dataset["test_X"])
    )

    print(f"Total rows: {total:,}")

    expected = {
        "train": EXPECTED_TRAIN_RATIO,
        "val": EXPECTED_VAL_RATIO,
        "test": EXPECTED_TEST_RATIO,
    }

    actual_ratios = {}

    for split in ["train", "val", "test"]:

        count = len(dataset[f"{split}_X"])
        actual = count / total
        expected_ratio = expected[split]

        actual_ratios[split] = actual

        print(
            f"  {split:<5}: "
            f"{count:,} rows | "
            f"actual={actual:.4f} | "
            f"expected={expected_ratio:.4f}"
        )

        if abs(actual - expected_ratio) > RATIO_TOLERANCE:
            raise ValueError(
                f"{dataset_name} {split} ratio is outside "
                f"allowed tolerance."
            )

    return {
        "total_rows": total,
        "actual_ratios": actual_ratios,
        "expected_ratios": expected,
    }


# ============================================================
# ROW HASHING
# ============================================================

def generate_row_hashes(X):
    """
    Generate deterministic SHA-256 hashes for feature rows.

    CSV floating-point representations are normalized before hashing
    so that identical feature rows receive identical hashes.
    """

    # Convert each row to a stable string representation.
    values = X.to_numpy(dtype=np.float64)

    hashes = set()

    for row in values:
        row_bytes = np.ascontiguousarray(row).tobytes()

        digest = hashlib.sha256(row_bytes).hexdigest()

        hashes.add(digest)

    return hashes


def overlap_count(hash_a, hash_b):
    return len(hash_a.intersection(hash_b))


# ============================================================
# WITHIN DATASET LEAKAGE
# ============================================================

def check_within_dataset_leakage(dataset, dataset_name):
    print_section(
        f"WITHIN-DATASET LEAKAGE CHECK"
    )

    print(
        f"\nGenerating row hashes for "
        f"{dataset_name}..."
    )

    train_hashes = generate_row_hashes(
        dataset["train_X"]
    )

    val_hashes = generate_row_hashes(
        dataset["val_X"]
    )

    test_hashes = generate_row_hashes(
        dataset["test_X"]
    )

    print(
        f"Train       : "
        f"{len(dataset['train_X']):,} rows | "
        f"{len(train_hashes):,} unique hashes"
    )

    print(
        f"Val         : "
        f"{len(dataset['val_X']):,} rows | "
        f"{len(val_hashes):,} unique hashes"
    )

    print(
        f"Test        : "
        f"{len(dataset['test_X']):,} rows | "
        f"{len(test_hashes):,} unique hashes"
    )

    train_val = overlap_count(
        train_hashes,
        val_hashes
    )

    train_test = overlap_count(
        train_hashes,
        test_hashes
    )

    val_test = overlap_count(
        val_hashes,
        test_hashes
    )

    print(
        f"\n{dataset_name} leakage results:"
    )

    print(
        f"Train ↔ Validation overlap : "
        f"{train_val:,}"
    )

    print(
        f"Train ↔ Test overlap       : "
        f"{train_test:,}"
    )

    print(
        f"Validation ↔ Test overlap  : "
        f"{val_test:,}"
    )

    if train_val == 0:
        print("✓ Train ↔ Validation: ZERO overlap")
    else:
        print(
            f"✗ Train ↔ Validation: "
            f"{train_val:,} overlap"
        )

    if train_test == 0:
        print("✓ Train ↔ Test: ZERO overlap")
    else:
        print(
            f"✗ Train ↔ Test: "
            f"{train_test:,} overlap"
        )

    if val_test == 0:
        print("✓ Validation ↔ Test: ZERO overlap")
    else:
        print(
            f"✗ Validation ↔ Test: "
            f"{val_test:,} overlap"
        )

    total_overlap = (
        train_val
        + train_test
        + val_test
    )

    if total_overlap != 0:
        raise ValueError(
            f"{dataset_name} contains "
            f"{total_overlap:,} cross-split duplicate rows."
        )

    return {
        "train_validation": train_val,
        "train_test": train_test,
        "validation_test": val_test,
        "total_overlap": total_overlap,
        "train_unique_hashes": len(train_hashes),
        "val_unique_hashes": len(val_hashes),
        "test_unique_hashes": len(test_hashes),
    }


# ============================================================
# CROSS DATASET TRAINING OVERLAP
# ============================================================

def check_cross_dataset_overlap(cic, unsw):
    print_section(
        "CROSS-DATASET TRAINING OVERLAP CHECK"
    )

    print("Generating CIC training hashes...")

    cic_hashes = generate_row_hashes(
        cic["train_X"]
    )

    print("Generating UNSW training hashes...")

    unsw_hashes = generate_row_hashes(
        unsw["train_X"]
    )

    overlap = overlap_count(
        cic_hashes,
        unsw_hashes
    )

    print(
        f"\nCIC train ↔ UNSW train overlap: "
        f"{overlap:,}"
    )

    if overlap == 0:
        print(
            "✓ No exact duplicate rows between "
            "CIC and UNSW training datasets"
        )
    else:
        print(
            f"✗ Cross-dataset training overlap "
            f"detected: {overlap:,}"
        )

        raise ValueError(
            "Cross-dataset training leakage detected."
        )

    return {
        "cic_train_unsw_train_overlap": overlap
    }


# ============================================================
# FINAL VALIDATION
# ============================================================

def validate_all(
    cic,
    unsw,
    feature_columns
):
    print_header(
        "CIC-IDS2017 + UNSW-NB15\n"
        "LEAKAGE-FREE TRANSFER SPLIT VALIDATION"
    )

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nSplit directory:")
    print(SPLIT_DIR)

    print("\nResults directory:")
    print(RESULTS_DIR)

    check_input_files()

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    # Feature structure
    print_section("FEATURE STRUCTURE VALIDATION")

    print("\nCIC-IDS2017 features:")

    for i, feature in enumerate(feature_columns, 1):
        print(f"{i:2d}. {feature}")

    print("✓ All CIC-IDS2017 split feature columns match")

    print("\nUNSW-NB15 features:")

    for i, feature in enumerate(feature_columns, 1):
        print(f"{i:2d}. {feature}")

    print("✓ All UNSW-NB15 split feature columns match")
    print("✓ CIC and UNSW feature columns match")
    print(f"✓ Feature count: {len(feature_columns)}")

    # --------------------------------------------------------
    # Numeric
    # --------------------------------------------------------

    print_section("NUMERIC DATA VALIDATION")

    validate_numeric_data(
        cic,
        "CIC-IDS2017"
    )

    validate_numeric_data(
        unsw,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    print_section("LABEL VALIDATION")

    validate_labels(
        cic,
        "CIC-IDS2017"
    )

    validate_labels(
        unsw,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Row counts
    # --------------------------------------------------------

    print_section("ROW COUNT VALIDATION")

    validate_row_counts(
        cic,
        "CIC-IDS2017"
    )

    validate_row_counts(
        unsw,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Label distributions
    # --------------------------------------------------------

    print_section("LABEL DISTRIBUTION VALIDATION")

    cic_distribution = label_distribution(
        cic,
        "CIC-IDS2017"
    )

    unsw_distribution = label_distribution(
        unsw,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Ratios
    # --------------------------------------------------------

    print_section("SPLIT SIZE / RATIO VALIDATION")

    cic_ratios = validate_split_ratios(
        cic,
        "CIC-IDS2017"
    )

    unsw_ratios = validate_split_ratios(
        unsw,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Within dataset leakage
    # --------------------------------------------------------

    print_section("WITHIN-DATASET LEAKAGE CHECK")

    cic_leakage = check_within_dataset_leakage(
        cic,
        "CIC-IDS2017"
    )

    unsw_leakage = check_within_dataset_leakage(
        unsw,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Cross dataset leakage
    # --------------------------------------------------------

    cross_dataset = check_cross_dataset_overlap(
        cic,
        unsw
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print_header(
        "FINAL LEAKAGE-FREE SPLIT VALIDATION"
    )

    print("✓ Dataset structure is valid")
    print("✓ All X/y row counts match")
    print("✓ ZERO within-dataset cross-split leakage")
    print("✓ ZERO cross-dataset training overlap")

    # --------------------------------------------------------
    # Report
    # --------------------------------------------------------

    report = {
        "project": "CIC-IDS2017 + UNSW-NB15",
        "validation_type": (
            "Leakage-Free Transfer Split Validation"
        ),
        "project_root": str(PROJECT_ROOT),
        "split_directory": str(SPLIT_DIR),
        "feature_count": len(feature_columns),
        "features": feature_columns,

        "split_ratios": {
            "train": EXPECTED_TRAIN_RATIO,
            "validation": EXPECTED_VAL_RATIO,
            "test": EXPECTED_TEST_RATIO,
        },

        "cic": {
            "train_rows": len(cic["train_X"]),
            "val_rows": len(cic["val_X"]),
            "test_rows": len(cic["test_X"]),
            "label_distribution": cic_distribution,
            "split_ratios": cic_ratios,
            "leakage": cic_leakage,
        },

        "unsw": {
            "train_rows": len(unsw["train_X"]),
            "val_rows": len(unsw["val_X"]),
            "test_rows": len(unsw["test_X"]),
            "label_distribution": unsw_distribution,
            "split_ratios": unsw_ratios,
            "leakage": unsw_leakage,
        },

        "cross_dataset": cross_dataset,

        "validation": {
            "structure_valid": True,
            "numeric_data_valid": True,
            "labels_valid": True,
            "row_counts_match": True,
            "within_dataset_leakage": False,
            "cross_dataset_training_overlap": False,
            "all_checks_passed": True,
        },
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print_section("SAVING VALIDATION REPORT")

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            indent=4
        )

    print(f"✓ {REPORT_FILE}")

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    start_time = time.time()

    print_header(
        "CIC-IDS2017 + UNSW-NB15\n"
        "LEAKAGE-FREE TRANSFER SPLIT VALIDATION"
    )

    print("\nProject root:")
    print(PROJECT_ROOT)

    print("\nSplit directory:")
    print(SPLIT_DIR)

    print("\nResults directory:")
    print(RESULTS_DIR)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    check_input_files()

    # --------------------------------------------------------
    # Load CIC
    # --------------------------------------------------------

    cic = load_dataset("cic")

    # --------------------------------------------------------
    # Load UNSW
    # --------------------------------------------------------

    unsw = load_dataset("unsw")

    # --------------------------------------------------------
    # Feature structure
    # --------------------------------------------------------

    feature_columns = validate_feature_structure(
        cic,
        unsw
    )

    # --------------------------------------------------------
    # Full validation
    # --------------------------------------------------------

    validate_all(
        cic,
        unsw,
        feature_columns
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print_header(
        "LEAKAGE-FREE TRANSFER SPLIT VALIDATION COMPLETED"
    )

    print(
        f"\nFeature count: "
        f"{len(feature_columns)}"
    )

    print("\nCIC-IDS2017:")
    print(
        f"  Train     : "
        f"{len(cic['train_X']):,}"
    )
    print(
        f"  Val       : "
        f"{len(cic['val_X']):,}"
    )
    print(
        f"  Test      : "
        f"{len(cic['test_X']):,}"
    )
    print(
        "  Cross-split overlap: 0"
    )

    print("\nUNSW-NB15:")
    print(
        f"  Train     : "
        f"{len(unsw['train_X']):,}"
    )
    print(
        f"  Val       : "
        f"{len(unsw['val_X']):,}"
    )
    print(
        f"  Test      : "
        f"{len(unsw['test_X']):,}"
    )
    print(
        "  Cross-split overlap: 0"
    )

    print(
        "\nCross-dataset train overlap: 0"
    )

    print(
        "\n✓ ALL LEAKAGE-FREE VALIDATION CHECKS PASSED"
    )

    print(
        "\nThe datasets are ready for "
        "cross-dataset transfer learning."
    )

    elapsed = time.time() - start_time

    print(
        f"\nTotal execution time: "
        f"{elapsed:.2f} seconds"
    )

    print("\nReport:")
    print(REPORT_FILE)


if __name__ == "__main__":
    main()