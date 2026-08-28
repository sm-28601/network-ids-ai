"""
CIC-IDS2017 Class Distribution Visualization

Generates:
1. Binary class distribution
2. Multi-class distribution

Input:
    data/processed/y_train.csv
    data/processed/y_test.csv

Output:
    results/class_distribution_binary.png
    results/class_distribution_multiclass.png
"""

import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_LABELS_PATH = "data/processed/y_train.csv"
TEST_LABELS_PATH = "data/processed/y_test.csv"

RESULTS_DIR = "results"

BINARY_OUTPUT = os.path.join(
    RESULTS_DIR,
    "class_distribution_binary.png"
)

MULTICLASS_OUTPUT = os.path.join(
    RESULTS_DIR,
    "class_distribution_multiclass.png"
)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 CLASS DISTRIBUTION VISUALIZATION")
    print("=" * 70)

    # --------------------------------------------------------
    # CREATE RESULTS DIRECTORY
    # --------------------------------------------------------

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --------------------------------------------------------
    # CHECK INPUT FILES
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("CHECKING INPUT FILES")
    print("-" * 70)

    if not os.path.exists(TRAIN_LABELS_PATH):
        print(f"✗ Missing: {TRAIN_LABELS_PATH}")
        return

    if not os.path.exists(TEST_LABELS_PATH):
        print(f"✗ Missing: {TEST_LABELS_PATH}")
        return

    print(f"✓ Found: {TRAIN_LABELS_PATH}")
    print(f"✓ Found: {TEST_LABELS_PATH}")

    # --------------------------------------------------------
    # LOAD LABEL DATA
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("LOADING LABEL DATA")
    print("-" * 70)

    print("Loading training labels...")
    train = pd.read_csv(TRAIN_LABELS_PATH)

    print("Loading testing labels...")
    test = pd.read_csv(TEST_LABELS_PATH)

    print(f"Training rows: {len(train):,}")
    print(f"Testing rows:  {len(test):,}")

    # ========================================================
    # 1. BINARY CLASS DISTRIBUTION
    # ========================================================

    print("\n" + "=" * 70)
    print("1. BINARY CLASS DISTRIBUTION")
    print("=" * 70)

    train_binary = train["Binary_Label"].value_counts().sort_index()
    test_binary = test["Binary_Label"].value_counts().sort_index()

    binary_labels = [
        "BENIGN",
        "ATTACK"
    ]

    train_values = [
        train_binary.get(0, 0),
        train_binary.get(1, 0)
    ]

    test_values = [
        test_binary.get(0, 0),
        test_binary.get(1, 0)
    ]

    print("\nTraining distribution:")

    for label, value in zip(binary_labels, train_values):
        percentage = value / len(train) * 100
        print(
            f"  {label:<10} {value:>10,} "
            f"({percentage:>6.2f}%)"
        )

    print("\nTesting distribution:")

    for label, value in zip(binary_labels, test_values):
        percentage = value / len(test) * 100
        print(
            f"  {label:<10} {value:>10,} "
            f"({percentage:>6.2f}%)"
        )

    # --------------------------------------------------------
    # BINARY PLOT
    # --------------------------------------------------------

    print("\nCreating binary class distribution plot...")

    x = range(len(binary_labels))
    width = 0.35

    plt.figure(figsize=(9, 6))

    plt.bar(
        [i - width / 2 for i in x],
        train_values,
        width=width,
        label="Training"
    )

    plt.bar(
        [i + width / 2 for i in x],
        test_values,
        width=width,
        label="Testing"
    )

    plt.title(
        "CIC-IDS2017 Binary Class Distribution"
    )

    plt.xlabel("Class")
    plt.ylabel("Number of Samples")

    plt.xticks(
        list(x),
        binary_labels
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        BINARY_OUTPUT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"✓ Saved to: {BINARY_OUTPUT}")

    # ========================================================
    # 2. MULTI-CLASS DISTRIBUTION
    # ========================================================

    print("\n" + "=" * 70)
    print("2. MULTI-CLASS DISTRIBUTION")
    print("=" * 70)

    train_multi = train["Label"].value_counts()
    test_multi = test["Label"].value_counts()

    # Keep training class order
    class_labels = train_multi.index.tolist()

    train_multi_values = [
        train_multi.get(label, 0)
        for label in class_labels
    ]

    test_multi_values = [
        test_multi.get(label, 0)
        for label in class_labels
    ]

    print("\nTraining distribution:")

    for label, value in zip(
        class_labels,
        train_multi_values
    ):

        percentage = value / len(train) * 100

        print(
            f"{label:<35} "
            f"{value:>10,} "
            f"({percentage:>7.3f}%)"
        )

    # --------------------------------------------------------
    # MULTI-CLASS PLOT
    # --------------------------------------------------------

    print("\nCreating multi-class distribution plot...")

    # Use logarithmic scale because of extreme imbalance
    x = range(len(class_labels))
    width = 0.35

    plt.figure(figsize=(16, 9))

    plt.bar(
        [i - width / 2 for i in x],
        train_multi_values,
        width=width,
        label="Training"
    )

    plt.bar(
        [i + width / 2 for i in x],
        test_multi_values,
        width=width,
        label="Testing"
    )

    plt.yscale("log")

    plt.title(
        "CIC-IDS2017 Multi-Class Distribution"
    )

    plt.xlabel("Attack / Traffic Class")
    plt.ylabel("Number of Samples (Log Scale)")

    plt.xticks(
        list(x),
        class_labels,
        rotation=75,
        ha="right"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        MULTICLASS_OUTPUT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"✓ Saved to: {MULTICLASS_OUTPUT}")

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("CLASS DISTRIBUTION VISUALIZATION COMPLETED")
    print("=" * 70)

    print("\nCreated files:")

    print(
        f"  ✓ {BINARY_OUTPUT}"
    )

    print(
        f"  ✓ {MULTICLASS_OUTPUT}"
    )

    print("\nImportant:")
    print(
        "  ✓ Binary distribution visualized"
    )
    print(
        "  ✓ Multi-class distribution visualized"
    )
    print(
        "  ✓ Log scale used for multi-class imbalance"
    )

    print("\n✓ Visualization completed successfully.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()