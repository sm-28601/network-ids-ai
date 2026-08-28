"""
CIC-IDS2017 + UNSW-NB15
CROSS-DATASET LEAKAGE AND SPLIT VALIDATION

Purpose:
1. Validate train/validation/test split integrity.
2. Check for duplicate rows across splits.
3. Check for overlap between CIC and UNSW datasets.
4. Validate label distributions.
5. Validate feature consistency.
6. Generate a final validation report before model training.
"""

from pathlib import Path
import json
import hashlib
import time

import numpy as np
import pandas as pd


# ======================================================================
# CONFIGURATION
# ======================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "transfer_splits"
RESULT_DIR = PROJECT_ROOT / "results" / "data_splits"

RANDOM_STATE = 42

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ======================================================================
# UTILITY FUNCTIONS
# ======================================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n{path}")

    print(f"✓ {path}")


def load_csv(path, description):
    print(f"\nLoading {description}:")
    print(path)

    start = time.time()
    df = pd.read_csv(path)

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")
    print(f"Load time: {time.time() - start:.2f} seconds")

    return df


def validate_numeric(df, dataset_name):
    if not all(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns):
        raise ValueError(
            f"{dataset_name} contains non-numeric feature columns."
        )

    values = df.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{dataset_name} contains NaN or infinite values."
        )

    print(f"✓ {dataset_name} contains only finite numeric values")


def row_hashes(df):
    """
    Generate deterministic row hashes.

    Used to detect exact duplicate feature rows between splits.
    """

    values = df.to_numpy(dtype=np.float64)

    hashes = []

    for row in values:
        row_bytes = np.ascontiguousarray(row).tobytes()
        hashes.append(hashlib.sha256(row_bytes).hexdigest())

    return set(hashes)


def calculate_distribution(y):
    counts = pd.Series(y).value_counts().sort_index()

    total = len(y)

    result = {}

    for label, count in counts.items():
        result[str(int(label))] = {
            "count": int(count),
            "percentage": float(count / total * 100)
        }

    return result


# ======================================================================
# MAIN
# ======================================================================

def main():

    start_time = time.time()

    print_header(
        "CIC-IDS2017 + UNSW-NB15\n"
        "CROSS-DATASET LEAKAGE AND SPLIT VALIDATION"
    )

    print(f"\nProject root:")
    print(PROJECT_ROOT)

    print(f"\nSplit directory:")
    print(SPLIT_DIR)

    print(f"\nResults directory:")
    print(RESULT_DIR)

    # ==================================================================
    # INPUT FILES
    # ==================================================================

    print_header("CHECKING INPUT FILES")

    required_files = [
        "cic_train_X.csv",
        "cic_train_y.csv",
        "cic_val_X.csv",
        "cic_val_y.csv",
        "cic_test_X.csv",
        "cic_test_y.csv",

        "unsw_train_X.csv",
        "unsw_train_y.csv",
        "unsw_val_X.csv",
        "unsw_val_y.csv",
        "unsw_test_X.csv",
        "unsw_test_y.csv",
    ]

    for filename in required_files:
        check_file(SPLIT_DIR / filename)

    # ==================================================================
    # LOAD CIC
    # ==================================================================

    print_header("LOADING CIC-IDS2017 SPLITS")

    cic_train_X = load_csv(
        SPLIT_DIR / "cic_train_X.csv",
        "CIC training features"
    )

    cic_val_X = load_csv(
        SPLIT_DIR / "cic_val_X.csv",
        "CIC validation features"
    )

    cic_test_X = load_csv(
        SPLIT_DIR / "cic_test_X.csv",
        "CIC test features"
    )

    cic_train_y = load_csv(
        SPLIT_DIR / "cic_train_y.csv",
        "CIC training labels"
    )

    cic_val_y = load_csv(
        SPLIT_DIR / "cic_val_y.csv",
        "CIC validation labels"
    )

    cic_test_y = load_csv(
        SPLIT_DIR / "cic_test_y.csv",
        "CIC test labels"
    )

    # ==================================================================
    # LOAD UNSW
    # ==================================================================

    print_header("LOADING UNSW-NB15 SPLITS")

    unsw_train_X = load_csv(
        SPLIT_DIR / "unsw_train_X.csv",
        "UNSW training features"
    )

    unsw_val_X = load_csv(
        SPLIT_DIR / "unsw_val_X.csv",
        "UNSW validation features"
    )

    unsw_test_X = load_csv(
        SPLIT_DIR / "unsw_test_X.csv",
        "UNSW test features"
    )

    unsw_train_y = load_csv(
        SPLIT_DIR / "unsw_train_y.csv",
        "UNSW training labels"
    )

    unsw_val_y = load_csv(
        SPLIT_DIR / "unsw_val_y.csv",
        "UNSW validation labels"
    )

    unsw_test_y = load_csv(
        SPLIT_DIR / "unsw_test_y.csv",
        "UNSW test labels"
    )

    # ==================================================================
    # VALIDATE FEATURE COLUMNS
    # ==================================================================

    print_header("FEATURE STRUCTURE VALIDATION")

    cic_columns = list(cic_train_X.columns)
    unsw_columns = list(unsw_train_X.columns)

    print("CIC features:")
    for i, feature in enumerate(cic_columns, 1):
        print(f"{i:2}. {feature}")

    if cic_columns != list(cic_val_X.columns):
        raise ValueError("CIC train/validation feature columns do not match.")

    if cic_columns != list(cic_test_X.columns):
        raise ValueError("CIC train/test feature columns do not match.")

    if unsw_columns != list(unsw_val_X.columns):
        raise ValueError("UNSW train/validation feature columns do not match.")

    if unsw_columns != list(unsw_test_X.columns):
        raise ValueError("UNSW train/test feature columns do not match.")

    if cic_columns != unsw_columns:
        raise ValueError(
            "CIC and UNSW feature columns do not match."
        )

    print(f"\n✓ All CIC split feature columns match")
    print(f"✓ All UNSW split feature columns match")
    print(f"✓ CIC and UNSW feature columns match")
    print(f"✓ Feature count: {len(cic_columns)}")

    # ==================================================================
    # NUMERIC VALIDATION
    # ==================================================================

    print_header("NUMERIC DATA VALIDATION")

    datasets = {
        "CIC train": cic_train_X,
        "CIC validation": cic_val_X,
        "CIC test": cic_test_X,
        "UNSW train": unsw_train_X,
        "UNSW validation": unsw_val_X,
        "UNSW test": unsw_test_X,
    }

    for name, df in datasets.items():
        validate_numeric(df, name)

    # ==================================================================
    # LABEL VALIDATION
    # ==================================================================

    print_header("LABEL VALIDATION")

    label_datasets = {
        "CIC train": cic_train_y,
        "CIC validation": cic_val_y,
        "CIC test": cic_test_y,
        "UNSW train": unsw_train_y,
        "UNSW validation": unsw_val_y,
        "UNSW test": unsw_test_y,
    }

    label_values = {}

    for name, df in label_datasets.items():

        if len(df.columns) != 1:
            raise ValueError(
                f"{name} should contain exactly one label column."
            )

        series = df.iloc[:, 0]

        if series.isna().any():
            raise ValueError(
                f"{name} contains missing labels."
            )

        unique_values = sorted(series.unique().tolist())

        if not set(unique_values).issubset({0, 1}):
            raise ValueError(
                f"{name} contains labels other than 0 and 1: "
                f"{unique_values}"
            )

        label_values[name] = series.to_numpy()

        print(
            f"✓ {name}: "
            f"{len(series):,} labels | "
            f"classes={unique_values}"
        )

    # ==================================================================
    # ROW COUNT VALIDATION
    # ==================================================================

    print_header("ROW COUNT VALIDATION")

    split_pairs = [
        ("CIC train", cic_train_X, cic_train_y),
        ("CIC validation", cic_val_X, cic_val_y),
        ("CIC test", cic_test_X, cic_test_y),

        ("UNSW train", unsw_train_X, unsw_train_y),
        ("UNSW validation", unsw_val_X, unsw_val_y),
        ("UNSW test", unsw_test_X, unsw_test_y),
    ]

    for name, X, y in split_pairs:

        if len(X) != len(y):
            raise ValueError(
                f"{name}: X/y length mismatch."
            )

        print(
            f"✓ {name:<18} "
            f"X={len(X):,} "
            f"y={len(y):,}"
        )

    # ==================================================================
    # LABEL DISTRIBUTIONS
    # ==================================================================

    print_header("LABEL DISTRIBUTION VALIDATION")

    distributions = {}

    for name, y in label_values.items():

        distribution = calculate_distribution(y)
        distributions[name] = distribution

        print(f"\n{name}")

        for label, values in distribution.items():
            print(
                f"  Label {label}: "
                f"{values['count']:,} "
                f"({values['percentage']:.2f}%)"
            )

    # ==================================================================
    # WITHIN-DATASET DUPLICATE CHECK
    # ==================================================================

    print_header("WITHIN-DATASET SPLIT LEAKAGE CHECK")

    print(
        "\nGenerating row hashes for CIC splits..."
    )

    cic_train_hashes = row_hashes(cic_train_X)
    cic_val_hashes = row_hashes(cic_val_X)
    cic_test_hashes = row_hashes(cic_test_X)

    cic_train_val_overlap = len(
        cic_train_hashes & cic_val_hashes
    )

    cic_train_test_overlap = len(
        cic_train_hashes & cic_test_hashes
    )

    cic_val_test_overlap = len(
        cic_val_hashes & cic_test_hashes
    )

    print(
        f"CIC train ↔ validation overlap : "
        f"{cic_train_val_overlap:,}"
    )

    print(
        f"CIC train ↔ test overlap       : "
        f"{cic_train_test_overlap:,}"
    )

    print(
        f"CIC validation ↔ test overlap  : "
        f"{cic_val_test_overlap:,}"
    )

    print(
        "\nGenerating row hashes for UNSW splits..."
    )

    unsw_train_hashes = row_hashes(unsw_train_X)
    unsw_val_hashes = row_hashes(unsw_val_X)
    unsw_test_hashes = row_hashes(unsw_test_X)

    unsw_train_val_overlap = len(
        unsw_train_hashes & unsw_val_hashes
    )

    unsw_train_test_overlap = len(
        unsw_train_hashes & unsw_test_hashes
    )

    unsw_val_test_overlap = len(
        unsw_val_hashes & unsw_test_hashes
    )

    print(
        f"UNSW train ↔ validation overlap : "
        f"{unsw_train_val_overlap:,}"
    )

    print(
        f"UNSW train ↔ test overlap       : "
        f"{unsw_train_test_overlap:,}"
    )

    print(
        f"UNSW validation ↔ test overlap  : "
        f"{unsw_val_test_overlap:,}"
    )

    within_dataset_leakage = (
        cic_train_val_overlap
        + cic_train_test_overlap
        + cic_val_test_overlap
        + unsw_train_val_overlap
        + unsw_train_test_overlap
        + unsw_val_test_overlap
    )

    if within_dataset_leakage == 0:
        print("\n✓ No exact duplicate feature rows detected between splits")
    else:
        print(
            f"\n⚠ WARNING: "
            f"{within_dataset_leakage:,} cross-split duplicate rows detected"
        )

    # ==================================================================
    # CROSS-DATASET OVERLAP
    # ==================================================================

    print_header("CROSS-DATASET OVERLAP CHECK")

    print(
        "\nChecking CIC and UNSW training feature overlap..."
    )

    cross_train_overlap = len(
        cic_train_hashes & unsw_train_hashes
    )

    print(
        f"CIC train ↔ UNSW train overlap: "
        f"{cross_train_overlap:,}"
    )

    if cross_train_overlap == 0:
        print(
            "✓ No exact duplicate rows between "
            "CIC and UNSW training datasets"
        )
    else:
        print(
            "⚠ WARNING: Exact feature-row overlap "
            "detected between CIC and UNSW"
        )

    # ==================================================================
    # SPLIT SIZE CHECK
    # ==================================================================

    print_header("SPLIT SIZE CHECK")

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

    print(f"CIC total reconstructed rows : {cic_total:,}")
    print(f"UNSW total reconstructed rows: {unsw_total:,}")

    if cic_total != 2_017_937:
        print(
            "⚠ CIC reconstructed row count differs "
            "from expected original dataset."
        )
    else:
        print("✓ CIC total row count is correct")

    if unsw_total != 2_058_992:
        print(
            "⚠ UNSW reconstructed row count differs "
            "from expected original dataset."
        )
    else:
        print("✓ UNSW total row count is correct")

    # ==================================================================
    # LABEL RATIO COMPARISON
    # ==================================================================

    print_header("LABEL RATIO CONSISTENCY")

    def attack_ratio(y):
        return float(np.mean(y))

    cic_ratios = {
        "train": attack_ratio(cic_train_y.iloc[:, 0].to_numpy()),
        "validation": attack_ratio(cic_val_y.iloc[:, 0].to_numpy()),
        "test": attack_ratio(cic_test_y.iloc[:, 0].to_numpy()),
    }

    unsw_ratios = {
        "train": attack_ratio(unsw_train_y.iloc[:, 0].to_numpy()),
        "validation": attack_ratio(unsw_val_y.iloc[:, 0].to_numpy()),
        "test": attack_ratio(unsw_test_y.iloc[:, 0].to_numpy()),
    }

    print("\nCIC attack ratios:")

    for split, ratio in cic_ratios.items():
        print(
            f"  {split:<12}: {ratio * 100:.2f}%"
        )

    print("\nUNSW attack ratios:")

    for split, ratio in unsw_ratios.items():
        print(
            f"  {split:<12}: {ratio * 100:.2f}%"
        )

    # ==================================================================
    # FINAL VALIDATION STATUS
    # ==================================================================

    print_header("FINAL LEAKAGE AND SPLIT VALIDATION")

    leakage_free = (
        within_dataset_leakage == 0
        and cross_train_overlap == 0
    )

    structure_valid = True

    try:

        for name, X, y in split_pairs:

            if len(X) != len(y):
                structure_valid = False

            if list(X.columns) != cic_columns:
                structure_valid = False

    except Exception:
        structure_valid = False

    if structure_valid:
        print("✓ Dataset structure is valid")
    else:
        print("✗ Dataset structure validation failed")

    if leakage_free:
        print("✓ No exact feature-row leakage detected")
    else:
        print("⚠ Potential leakage detected")

    # ==================================================================
    # SAVE REPORT
    # ==================================================================

    report = {
        "project": "CIC-IDS2017 + UNSW-NB15",
        "validation": "cross-dataset leakage and split validation",

        "random_state": RANDOM_STATE,

        "feature_count": len(cic_columns),

        "features": cic_columns,

        "cic": {
            "train_rows": int(len(cic_train_X)),
            "validation_rows": int(len(cic_val_X)),
            "test_rows": int(len(cic_test_X)),
            "total_rows": int(cic_total),
            "label_distributions": distributions["CIC train"],
            "attack_ratios": cic_ratios,
        },

        "unsw": {
            "train_rows": int(len(unsw_train_X)),
            "validation_rows": int(len(unsw_val_X)),
            "test_rows": int(len(unsw_test_X)),
            "total_rows": int(unsw_total),
            "label_distributions": distributions["UNSW train"],
            "attack_ratios": unsw_ratios,
        },

        "within_dataset_overlap": {
            "cic_train_validation": int(cic_train_val_overlap),
            "cic_train_test": int(cic_train_test_overlap),
            "cic_validation_test": int(cic_val_test_overlap),

            "unsw_train_validation": int(unsw_train_val_overlap),
            "unsw_train_test": int(unsw_train_test_overlap),
            "unsw_validation_test": int(unsw_val_test_overlap),
        },

        "cross_dataset_overlap": {
            "cic_train_unsw_train": int(cross_train_overlap)
        },

        "validation_status": {
            "structure_valid": bool(structure_valid),
            "leakage_free": bool(leakage_free),
            "ready_for_model_training": bool(
                structure_valid and leakage_free
            ),
        },

        "execution_time_seconds": round(
            time.time() - start_time, 2
        ),
    }

    report_path = (
        RESULT_DIR
        / "transfer_split_validation_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=4
        )

    print("\n✓ Final report saved:")
    print(report_path)

    # ==================================================================
    # FINAL MESSAGE
    # ==================================================================

    print_header(
        "CROSS-DATASET LEAKAGE AND SPLIT VALIDATION COMPLETED"
    )

    print(
        f"\nCIC rows  : {cic_total:,}"
    )

    print(
        f"UNSW rows : {unsw_total:,}"
    )

    print(
        f"Features  : {len(cic_columns)}"
    )

    print(
        f"\nWithin-dataset duplicate overlap: "
        f"{within_dataset_leakage:,}"
    )

    print(
        f"Cross-dataset train overlap     : "
        f"{cross_train_overlap:,}"
    )

    if structure_valid and leakage_free:

        print(
            "\n✓ DATASETS PASSED LEAKAGE VALIDATION"
        )

        print(
            "✓ DATASETS ARE READY FOR MODEL TRAINING"
        )

        print(
            "\nNEXT STEP:"
        )

        print(
            "Begin baseline model training on CIC-IDS2017."
        )

    else:

        print(
            "\n⚠ VALIDATION FOUND POTENTIAL ISSUES"
        )

        print(
            "Review the report before model training."
        )

    print(
        f"\nTotal execution time: "
        f"{time.time() - start_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()