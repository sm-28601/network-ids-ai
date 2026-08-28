"""
CIC-IDS2017 Confusion Matrix Visualization

Generates confusion matrix plots for:
1. Binary classification
2. Multi-class classification

Input:
    data/processed/X_test_scaled.csv
    data/processed/y_test.csv
    models/binary_random_forest.pkl
    models/multiclass_random_forest.pkl

Output:
    results/confusion_matrix_binary.png
    results/confusion_matrix_multiclass.png
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix


# ============================================================
# CONFIGURATION
# ============================================================

X_TEST_PATH = "data/processed/X_test_scaled.csv"
Y_TEST_PATH = "data/processed/y_test.csv"

BINARY_MODEL_PATH = "models/binary_random_forest.pkl"
MULTICLASS_MODEL_PATH = "models/multiclass_random_forest.pkl"

RESULTS_DIR = "results"

BINARY_OUTPUT = os.path.join(
    RESULTS_DIR,
    "confusion_matrix_binary.png"
)

MULTICLASS_OUTPUT = os.path.join(
    RESULTS_DIR,
    "confusion_matrix_multiclass.png"
)


# ============================================================
# HELPER FUNCTION
# ============================================================

def plot_confusion_matrix(
    cm,
    labels,
    title,
    output_path,
    figsize=(8, 6)
):
    """
    Plot and save a confusion matrix.
    """

    plt.figure(figsize=figsize)

    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    tick_marks = range(len(labels))

    plt.xticks(
        tick_marks,
        labels,
        rotation=90
    )

    plt.yticks(
        tick_marks,
        labels
    )

    # Add values inside cells
    threshold = cm.max() / 2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            plt.text(
                j,
                i,
                format(cm[i, j], ","),
                horizontalalignment="center",
                verticalalignment="center"
            )

    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 CONFUSION MATRIX VISUALIZATION")
    print("=" * 70)

    # --------------------------------------------------------
    # CREATE RESULTS DIRECTORY
    # --------------------------------------------------------

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("CHECKING INPUT FILES")
    print("-" * 70)

    required_files = [
        X_TEST_PATH,
        Y_TEST_PATH,
        BINARY_MODEL_PATH,
        MULTICLASS_MODEL_PATH
    ]

    for file_path in required_files:

        if not os.path.exists(file_path):
            print(f"✗ Missing: {file_path}")
            return

        print(f"✓ Found: {file_path}")

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("LOADING TEST DATA")
    print("-" * 70)

    print("Loading X_test...")
    X_test = pd.read_csv(X_TEST_PATH)

    print("Loading y_test...")
    y_test = pd.read_csv(Y_TEST_PATH)

    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    # --------------------------------------------------------
    # ========================================================
    # BINARY CLASSIFICATION
    # ========================================================
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("1. BINARY CLASSIFICATION")
    print("=" * 70)

    print("\nLoading binary model...")

    binary_model = joblib.load(BINARY_MODEL_PATH)

    print("✓ Binary model loaded")

    # Get binary labels
    y_binary = y_test["Binary_Label"]

    print("\nGenerating binary predictions...")

    binary_predictions = binary_model.predict(X_test)

    print("✓ Predictions generated")

    # Confusion matrix
    binary_cm = confusion_matrix(
        y_binary,
        binary_predictions
    )

    print("\nBinary Confusion Matrix:")
    print(binary_cm)

    binary_labels = [
        "BENIGN",
        "ATTACK"
    ]

    print("\nCreating binary confusion matrix plot...")

    plot_confusion_matrix(
        binary_cm,
        binary_labels,
        "CIC-IDS2017 Binary Classification Confusion Matrix",
        BINARY_OUTPUT,
        figsize=(7, 6)
    )

    print(f"✓ Saved to: {BINARY_OUTPUT}")

    # --------------------------------------------------------
    # ========================================================
    # MULTI-CLASS CLASSIFICATION
    # ========================================================
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("2. MULTI-CLASS CLASSIFICATION")
    print("=" * 70)

    print("\nLoading multi-class model...")

    multiclass_model = joblib.load(
        MULTICLASS_MODEL_PATH
    )

    print("✓ Multi-class model loaded")

    # Get original attack labels
    y_multiclass = y_test["Label"]

    print("\nGenerating multi-class predictions...")

    multiclass_predictions = multiclass_model.predict(X_test)

    print("✓ Predictions generated")

    # Get model class order
    multiclass_labels = list(
        multiclass_model.classes_
    )

    print(f"\nNumber of classes: {len(multiclass_labels)}")

    print("\nClasses:")

    for i, label in enumerate(multiclass_labels):
        print(f"  {i}: {label}")

    # Confusion matrix
    multiclass_cm = confusion_matrix(
        y_multiclass,
        multiclass_predictions,
        labels=multiclass_labels
    )

    print("\nMulti-class Confusion Matrix:")
    print(multiclass_cm)

    print("\nCreating multi-class confusion matrix plot...")

    plot_confusion_matrix(
        multiclass_cm,
        multiclass_labels,
        "CIC-IDS2017 Multi-Class Classification Confusion Matrix",
        MULTICLASS_OUTPUT,
        figsize=(15, 13)
    )

    print(f"✓ Saved to: {MULTICLASS_OUTPUT}")

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CONFUSION MATRIX VISUALIZATION COMPLETED")
    print("=" * 70)

    print("\nCreated files:")

    print(f"  ✓ {BINARY_OUTPUT}")
    print(f"  ✓ {MULTICLASS_OUTPUT}")

    print("\nThese plots can be used in:")
    print("  - Project documentation")
    print("  - README")
    print("  - Final report")
    print("  - Presentation")
    print("  - Model performance analysis")

    print("\n✓ Visualization completed successfully.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()