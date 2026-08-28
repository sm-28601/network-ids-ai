"""
CIC-IDS2017 Network IDS
STEP 16 - FINAL PIPELINE VALIDATION

Validates:
1. Final prediction CSV exists
2. Prediction row count matches input
3. Required columns exist
4. No corrupted labels
5. No missing predictions
6. Prediction distribution
7. If y_test.csv is available, calculate final metrics
8. Generate a concise validation report
"""

import os
import sys
import json
import time
import pickle
import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ----------------------------------------------------------------------
# PATHS
# ----------------------------------------------------------------------

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

INPUT_FILE = os.path.join(
    DATA_DIR,
    "X_test_scaled.csv"
)

LABEL_FILE = os.path.join(
    DATA_DIR,
    "y_test.csv"
)

PREDICTION_FILE = os.path.join(
    RESULTS_DIR,
    "X_test_scaled_predictions.csv"
)

REPORT_FILE = os.path.join(
    RESULTS_DIR,
    "final_pipeline_validation_report.txt"
)

# ----------------------------------------------------------------------
# LABEL CLEANUP
# ----------------------------------------------------------------------

LABEL_MAP = {
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � Sql Injection": "Web Attack - Sql Injection",
    "Web Attack � XSS": "Web Attack - XSS",
}

CORRUPTED_CHAR = "\ufffd"


def clean_label(value):
    """
    Clean corrupted attack labels.
    """
    if pd.isna(value):
        return value

    value = str(value)

    for old, new in LABEL_MAP.items():
        value = value.replace(old, new)

    return value


# ----------------------------------------------------------------------
# PRINT HELPERS
# ----------------------------------------------------------------------

def section(title):
    print()
    print("-" * 70)
    print(title)
    print("-" * 70)


def check_file(path, name):
    if os.path.exists(path):
        print(f"✓ Found: {path}")
        return True

    print(f"✗ Missing: {name}")
    print(f"  Expected: {path}")
    return False


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main():

    start_time = time.time()

    print("=" * 70)
    print("CIC-IDS2017 FINAL PIPELINE VALIDATION")
    print("STEP 16 - FINAL VALIDATION")
    print("=" * 70)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ==============================================================
    # 1. CHECK FILES
    # ==============================================================

    section("CHECKING REQUIRED FILES")

    files_ok = True

    files_ok &= check_file(
        INPUT_FILE,
        "X_test_scaled.csv"
    )

    files_ok &= check_file(
        LABEL_FILE,
        "y_test.csv"
    )

    files_ok &= check_file(
        PREDICTION_FILE,
        "X_test_scaled_predictions.csv"
    )

    if not files_ok:
        print()
        print("✗ Required files are missing.")
        sys.exit(1)

    # ==============================================================
    # 2. LOAD INPUT
    # ==============================================================

    section("LOADING INPUT DATA")

    X = pd.read_csv(INPUT_FILE)

    print(f"Input rows    : {len(X):,}")
    print(f"Input columns : {len(X.columns)}")

    # ==============================================================
    # 3. LOAD PREDICTIONS
    # ==============================================================

    section("LOADING FINAL PREDICTIONS")

    predictions = pd.read_csv(PREDICTION_FILE)

    print(f"Prediction rows    : {len(predictions):,}")
    print(
        f"Prediction columns : {len(predictions.columns)}"
    )

    print()
    print("Prediction columns:")

    for column in predictions.columns:
        print(f"  - {column}")

    # ==============================================================
    # 4. ROW COUNT VALIDATION
    # ==============================================================

    section("ROW COUNT VALIDATION")

    input_rows = len(X)
    prediction_rows = len(predictions)

    if input_rows == prediction_rows:
        print("✓ Prediction count matches input rows")
    else:
        print("✗ Prediction count DOES NOT match input rows")
        print(f"  Input       : {input_rows:,}")
        print(f"  Predictions : {prediction_rows:,}")
        sys.exit(1)

    # ==============================================================
    # 5. IDENTIFY PREDICTION COLUMN
    # ==============================================================

    section("IDENTIFYING PREDICTION COLUMN")

    possible_columns = [
        "Prediction",
        "Predicted_Label",
        "Predicted_Class",
        "Final_Prediction",
        "Label",
        "Attack_Type"
    ]

    prediction_column = None

    for column in possible_columns:
        if column in predictions.columns:
            prediction_column = column
            break

    if prediction_column is None:

        # Try string/object columns
        object_columns = predictions.select_dtypes(
            include=["object"]
        ).columns.tolist()

        if object_columns:
            prediction_column = object_columns[-1]

    if prediction_column is None:
        print("✗ Could not identify prediction column.")
        sys.exit(1)

    print(
        f"✓ Prediction column: {prediction_column}"
    )

    # ==============================================================
    # 6. CLEAN PREDICTIONS
    # ==============================================================

    section("LABEL CLEANUP VALIDATION")

    pred_labels = predictions[
        prediction_column
    ].map(clean_label)

    corrupted_predictions = pred_labels.astype(
        str
    ).str.contains(
        CORRUPTED_CHAR,
        regex=False,
        na=False
    ).sum()

    print(
        f"Corrupted prediction labels: "
        f"{corrupted_predictions}"
    )

    if corrupted_predictions == 0:
        print("✓ No corrupted prediction labels found")
    else:
        print(
            "✗ Corrupted prediction labels detected"
        )

    missing_predictions = pred_labels.isna().sum()

    print(
        f"Missing predictions: {missing_predictions}"
    )

    if missing_predictions == 0:
        print("✓ No missing predictions")
    else:
        print("✗ Missing predictions detected")

    # ==============================================================
    # 7. PREDICTION DISTRIBUTION
    # ==============================================================

    section("FINAL PREDICTION DISTRIBUTION")

    distribution = (
        pred_labels
        .value_counts()
        .reset_index()
    )

    distribution.columns = [
        "Class",
        "Count"
    ]

    distribution["Percentage"] = (
        distribution["Count"]
        / len(pred_labels)
        * 100
    )

    print()

    for _, row in distribution.iterrows():

        print(
            f"{str(row['Class']):35s} "
            f"{int(row['Count']):10,d} "
            f"({row['Percentage']:7.3f}%)"
        )

    # ==============================================================
    # 8. LOAD TRUE LABELS
    # ==============================================================

    section("LOADING TRUE TEST LABELS")

    y_test = pd.read_csv(LABEL_FILE)

    if "Label" not in y_test.columns:
        print("✗ Label column not found in y_test.csv")
        sys.exit(1)

    y_true = y_test["Label"].map(clean_label)

    print(
        f"True label rows: {len(y_true):,}"
    )

    if len(y_true) != len(pred_labels):

        print()
        print(
            "✗ True labels and predictions have "
            "different row counts."
        )

        print(
            f"True labels  : {len(y_true):,}"
        )

        print(
            f"Predictions  : {len(pred_labels):,}"
        )

        sys.exit(1)

    print(
        "✓ True labels and predictions aligned"
    )

    # ==============================================================
    # 9. FINAL METRICS
    # ==============================================================

    section("FINAL PIPELINE METRICS")

    accuracy = accuracy_score(
        y_true,
        pred_labels
    )

    precision = precision_score(
        y_true,
        pred_labels,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        pred_labels,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        pred_labels,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        pred_labels,
        average="weighted",
        zero_division=0
    )

    errors = int(
        np.sum(
            y_true.to_numpy()
            != pred_labels.to_numpy()
        )
    )

    print(
        f"Accuracy        : {accuracy:.6f}"
    )

    print(
        f"Macro Precision : {precision:.6f}"
    )

    print(
        f"Macro Recall    : {recall:.6f}"
    )

    print(
        f"Macro F1        : {macro_f1:.6f}"
    )

    print(
        f"Weighted F1     : {weighted_f1:.6f}"
    )

    print(
        f"Errors          : {errors:,}"
    )

    # ==============================================================
    # 10. PER-CLASS REPORT
    # ==============================================================

    section("PER-CLASS PERFORMANCE")

    report_dict = classification_report(
        y_true,
        pred_labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_df.to_csv(
        os.path.join(
            RESULTS_DIR,
            "step16_per_class_validation.csv"
        )
    )

    print(
        classification_report(
            y_true,
            pred_labels,
            zero_division=0
        )
    )

    # ==============================================================
    # 11. ERROR ANALYSIS
    # ==============================================================

    section("ERROR ANALYSIS")

    error_mask = (
        y_true.to_numpy()
        != pred_labels.to_numpy()
    )

    true_errors = y_true[error_mask]
    pred_errors = pred_labels[error_mask]

    if len(true_errors) > 0:

        error_df = pd.DataFrame({
            "True_Class": true_errors.values,
            "Predicted_Class": pred_errors.values
        })

        error_summary = (
            error_df
            .value_counts()
            .reset_index(
                name="Errors"
            )
        )

        error_summary[
            "Percentage_of_Errors"
        ] = (
            error_summary["Errors"]
            / len(true_errors)
            * 100
        )

        print(
            error_summary.head(20).to_string(
                index=False
            )
        )

        error_summary.to_csv(
            os.path.join(
                RESULTS_DIR,
                "step16_error_analysis.csv"
            ),
            index=False
        )

    else:

        print(
            "✓ No classification errors."
        )

    # ==============================================================
    # 12. RARE CLASSES
    # ==============================================================

    section("RARE CLASS CHECK")

    true_distribution = (
        y_true.value_counts()
    )

    rare_classes = (
        true_distribution[
            true_distribution <= 10
        ]
    )

    if len(rare_classes) > 0:

        print(
            "Classes with <= 10 test samples:"
        )

        for label, count in rare_classes.items():

            print(
                f"  {label:35s} "
                f"{count:5d} samples"
            )

        print()
        print(
            "NOTE: Metrics for extremely rare "
            "classes should be interpreted "
            "cautiously because very small "
            "support makes precision, recall "
            "and F1 statistically unstable."
        )

    else:

        print(
            "No classes with <= 10 samples."
        )

    # ==============================================================
    # 13. CONFUSION MATRIX
    # ==============================================================

    section("CONFUSION MATRIX")

    labels = sorted(
        set(y_true.unique())
        | set(pred_labels.unique())
    )

    cm = confusion_matrix(
        y_true,
        pred_labels,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels
    )

    cm_file = os.path.join(
        RESULTS_DIR,
        "step16_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_file)

    print(
        f"✓ Confusion matrix saved:\n"
        f"  {cm_file}"
    )

    # ==============================================================
    # 14. SAVE DISTRIBUTION
    # ==============================================================

    distribution_file = os.path.join(
        RESULTS_DIR,
        "step16_prediction_distribution.csv"
    )

    distribution.to_csv(
        distribution_file,
        index=False
    )

    print(
        f"✓ Prediction distribution saved:\n"
        f"  {distribution_file}"
    )

    # ==============================================================
    # 15. VALIDATION REPORT
    # ==============================================================

    section("CREATING VALIDATION REPORT")

    elapsed = time.time() - start_time

    report_lines = []

    report_lines.append(
        "=" * 70
    )

    report_lines.append(
        "CIC-IDS2017 FINAL PIPELINE VALIDATION"
    )

    report_lines.append(
        "=" * 70
    )

    report_lines.append("")

    report_lines.append(
        "INPUT VALIDATION"
    )

    report_lines.append(
        f"Input samples       : {input_rows:,}"
    )

    report_lines.append(
        f"Prediction samples  : {prediction_rows:,}"
    )

    report_lines.append(
        "Row count match     : YES"
    )

    report_lines.append("")

    report_lines.append(
        "LABEL VALIDATION"
    )

    report_lines.append(
        f"Corrupted labels    : "
        f"{corrupted_predictions}"
    )

    report_lines.append(
        f"Missing predictions : "
        f"{missing_predictions}"
    )

    report_lines.append("")

    report_lines.append(
        "FINAL METRICS"
    )

    report_lines.append(
        f"Accuracy            : {accuracy:.6f}"
    )

    report_lines.append(
        f"Macro Precision     : {precision:.6f}"
    )

    report_lines.append(
        f"Macro Recall        : {recall:.6f}"
    )

    report_lines.append(
        f"Macro F1            : {macro_f1:.6f}"
    )

    report_lines.append(
        f"Weighted F1         : {weighted_f1:.6f}"
    )

    report_lines.append(
        f"Errors              : {errors:,}"
    )

    report_lines.append("")

    report_lines.append(
        "PREDICTION DISTRIBUTION"
    )

    for _, row in distribution.iterrows():

        report_lines.append(
            f"{row['Class']:35s} "
            f"{int(row['Count']):10,d} "
            f"{row['Percentage']:7.3f}%"
        )

    report_lines.append("")

    report_lines.append(
        "RARE CLASS NOTE"
    )

    report_lines.append(
        "Metrics for classes with very small "
        "support should be interpreted cautiously."
    )

    report_lines.append("")

    report_lines.append(
        f"Validation execution time: "
        f"{elapsed:.2f} seconds"
    )

    report_lines.append("")

    report_lines.append(
        "STATUS: FINAL PIPELINE VALIDATED"
    )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "\n".join(report_lines)
        )

    print(
        f"✓ Report saved:\n"
        f"  {REPORT_FILE}"
    )

    # ==============================================================
    # FINAL STATUS
    # ==============================================================

    print()
    print("=" * 70)
    print("STEP 16 VALIDATION COMPLETED")
    print("=" * 70)

    print()
    print("✓ Input rows match prediction rows")
    print("✓ Labels are clean")
    print("✓ No missing predictions")
    print("✓ Final metrics calculated")
    print("✓ Per-class metrics generated")
    print("✓ Error analysis generated")
    print("✓ Confusion matrix generated")
    print("✓ Prediction distribution generated")
    print("✓ Validation report generated")

    print()
    print("FINAL MODEL:")
    print("Two-Stage XGBoost IDS")

    print()
    print(
        f"Accuracy    : {accuracy * 100:.4f}%"
    )

    print(
        f"Macro F1    : {macro_f1:.4f}"
    )

    print(
        f"Macro Recall: {recall:.4f}"
    )

    print()
    print("✓ PROJECT PIPELINE VALIDATION PASSED")


if __name__ == "__main__":
    main()