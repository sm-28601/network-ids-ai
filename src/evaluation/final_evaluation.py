"""
CIC-IDS2017 FINAL MODEL EVALUATION
STEP 16 - CORRECT FINAL EVALUATION

Models:
1. Baseline Random Forest
2. IDRandom-Forest
3. Single-stage XGBoost
4. Two-stage XGBoost

Important:
The saved xgboost_multiclass.pkl may be a dictionary containing
the actual XGBClassifier under the key "model".

Stage 1 uses the 15-class XGBoost model:
    class 0  -> BENIGN
    class >0 -> ATTACK

Predicted ATTACK samples are then passed to Stage 2.
"""

import os
import sys
import json
import time
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results"

X_TEST_PATH = DATA_DIR / "X_test_scaled.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"
FEATURE_PATH = DATA_DIR / "selected_features.json"

BASELINE_RF_PATH = MODEL_DIR / "multiclass_random_forest.pkl"
ID_RF_PATH = MODEL_DIR / "id_random_forest.pkl"
XGB_PATH = MODEL_DIR / "xgboost_multiclass.pkl"
STAGE2_PATH = MODEL_DIR / "stage2_xgboost_attack.pkl"
STAGE2_ENCODER_PATH = MODEL_DIR / "stage2_label_encoder.pkl"


# ============================================================
# LABEL CLEANUP
# ============================================================

LABEL_CLEANUP = {
    "Web Attack \ufffd Brute Force": "Web Attack - Brute Force",
    "Web Attack \ufffd Sql Injection": "Web Attack - Sql Injection",
    "Web Attack \ufffd XSS": "Web Attack - XSS",

    # Also handle possible already-clean variants.
    "Web Attack – Brute Force": "Web Attack - Brute Force",
    "Web Attack – Sql Injection": "Web Attack - Sql Injection",
    "Web Attack – XSS": "Web Attack - XSS",
}


def clean_label(value):
    """Clean corrupted attack labels."""
    if pd.isna(value):
        return value

    value = str(value)

    for old, new in LABEL_CLEANUP.items():
        value = value.replace(old, new)

    return value


# ============================================================
# STANDARD CLASS ORDER
# ============================================================

CLASS_ORDER = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack - Brute Force",
    "Web Attack - Sql Injection",
    "Web Attack - XSS",
]


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def print_header(title):
    print()
    print("-" * 70)
    print(title)
    print("-" * 70)


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    print(f"✓ Found: {path}")


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def extract_xgb_model(obj):
    """
    Handles both:
        XGBClassifier
    and:
        {"model": XGBClassifier, ...}
    """

    if hasattr(obj, "predict"):
        return obj

    if isinstance(obj, dict):

        preferred_keys = [
            "model",
            "xgb_model",
            "classifier",
            "estimator",
        ]

        for key in preferred_keys:
            if key in obj and hasattr(obj[key], "predict"):
                print(f"✓ Using XGBoost model from dictionary key: '{key}'")
                return obj[key]

        for key, value in obj.items():
            if hasattr(value, "predict"):
                print(f"✓ Using XGBoost model from dictionary key: '{key}'")
                return value

    raise TypeError(
        "Could not extract an ML model with a predict() method."
    )


def get_feature_columns(features):
    """
    selected_features.json may be:
        list
    or:
        {"selected_features": [...]}
    """

    if isinstance(features, list):
        return features

    if isinstance(features, dict):

        possible_keys = [
            "selected_features",
            "features",
            "top_features",
            "feature_names",
        ]

        for key in possible_keys:
            if key in features:
                return features[key]

    raise ValueError(
        "Could not determine selected feature list from selected_features.json"
    )


def normalize_prediction_labels(predictions, model=None):
    """
    Convert model predictions into clean string labels.

    Handles:
        integer class IDs
        numpy integer IDs
        string labels
    """

    predictions = np.asarray(predictions)

    # String/object predictions
    if predictions.dtype.kind in {"U", "S", "O"}:

        cleaned = []

        for value in predictions:
            value = clean_label(value)

            # Sometimes prediction may be "0", "1", etc.
            try:
                numeric = int(value)

                if 0 <= numeric < len(CLASS_ORDER):
                    cleaned.append(CLASS_ORDER[numeric])
                    continue
            except Exception:
                pass

            cleaned.append(value)

        return np.asarray(cleaned, dtype=object)

    # Numeric predictions
    cleaned = []

    for value in predictions:

        index = int(value)

        if 0 <= index < len(CLASS_ORDER):
            cleaned.append(CLASS_ORDER[index])
        else:
            cleaned.append(f"UNKNOWN_CLASS_{index}")

    return np.asarray(cleaned, dtype=object)


def calculate_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average="weighted",
        zero_division=0,
    )[2]

    errors = int(np.sum(y_true != y_pred))

    return {
        "Accuracy": accuracy,
        "Macro_Precision": precision,
        "Macro_Recall": recall,
        "Macro_F1": f1,
        "Weighted_F1": weighted_f1,
        "Errors": errors,
    }


def evaluate_standard_model(model, X, y_true, name):
    print_header(name)

    print(f"Features: {X.shape[1]}")
    print("Generating predictions...")

    start = time.perf_counter()

    raw_predictions = model.predict(X)

    elapsed = time.perf_counter() - start

    predictions = normalize_prediction_labels(
        raw_predictions,
        model=model,
    )

    metrics = calculate_metrics(y_true, predictions)

    metrics["Model"] = name
    metrics["Features"] = X.shape[1]
    metrics["Feature_Reduction_%"] = (
        (70 - X.shape[1]) / 70 * 100
    )
    metrics["Prediction_Time_Seconds"] = elapsed

    print(f"Accuracy        : {metrics['Accuracy']:.6f}")
    print(f"Macro Precision : {metrics['Macro_Precision']:.6f}")
    print(f"Macro Recall    : {metrics['Macro_Recall']:.6f}")
    print(f"Macro F1        : {metrics['Macro_F1']:.6f}")
    print(f"Weighted F1     : {metrics['Weighted_F1']:.6f}")
    print(f"Errors          : {metrics['Errors']:,}")
    print(f"Prediction time : {elapsed:.3f} seconds")

    return metrics, predictions


# ============================================================
# TWO-STAGE PIPELINE
# ============================================================

def evaluate_two_stage(
    stage1_model,
    stage2_model,
    stage2_encoder,
    X,
    y_true,
):
    print_header("FINAL TWO-STAGE XGBOOST PIPELINE")

    print("Stage 1: BENIGN / ATTACK")
    print("Stage 2: Attack Type")

    # --------------------------------------------------------
    # STAGE 1
    # --------------------------------------------------------

    print()
    print("Running Stage 1 XGBoost...")

    start_stage1 = time.perf_counter()

    raw_stage1 = stage1_model.predict(X)

    stage1_time = time.perf_counter() - start_stage1

    raw_stage1 = np.asarray(raw_stage1).reshape(-1)

    # IMPORTANT:
    #
    # The Stage 1 model is actually a 15-class XGBoost.
    #
    # Class 0 = BENIGN
    # Classes 1..14 = ATTACK
    #
    # Therefore:
    #
    # prediction == 0 -> BENIGN
    # prediction != 0 -> ATTACK

    stage1_attack_mask = raw_stage1 != 0
    stage1_benign_mask = raw_stage1 == 0

    print(f"Stage 1 prediction time: {stage1_time:.3f} seconds")
    print(
        f"Predicted BENIGN: {np.sum(stage1_benign_mask):,}"
    )
    print(
        f"Predicted ATTACK: {np.sum(stage1_attack_mask):,}"
    )

    # --------------------------------------------------------
    # FINAL PREDICTION ARRAY
    # --------------------------------------------------------

    final_predictions = np.full(
        len(X),
        "BENIGN",
        dtype=object,
    )

    # --------------------------------------------------------
    # STAGE 2
    # --------------------------------------------------------

    attack_indices = np.where(stage1_attack_mask)[0]

    print()
    print("Stage 2: Attack Type")
    print(
        f"Samples sent to Stage 2: {len(attack_indices):,}"
    )

    stage2_time = 0.0

    if len(attack_indices) > 0:

        X_attack = X.iloc[attack_indices]

        print("Running Stage 2 XGBoost...")

        start_stage2 = time.perf_counter()

        raw_stage2 = stage2_model.predict(X_attack)

        stage2_time = time.perf_counter() - start_stage2

        raw_stage2 = np.asarray(raw_stage2).reshape(-1)

        # LabelEncoder converts:
        #
        # 0 -> Bot
        # 1 -> DDoS
        # ...
        #
        # inverse_transform converts model IDs
        # back to original attack labels.

        try:
            attack_labels = stage2_encoder.inverse_transform(
                raw_stage2.astype(int)
            )
        except Exception:

            # Some XGBoost versions may return floats.
            attack_labels = stage2_encoder.inverse_transform(
                np.rint(raw_stage2).astype(int)
            )

        attack_labels = np.asarray(
            [clean_label(x) for x in attack_labels],
            dtype=object,
        )

        final_predictions[attack_indices] = attack_labels

        print(
            f"Stage 2 prediction time: {stage2_time:.3f} seconds"
        )

    else:
        print("No attack samples were sent to Stage 2.")

    # --------------------------------------------------------
    # FINAL METRICS
    # --------------------------------------------------------

    total_time = stage1_time + stage2_time

    metrics = calculate_metrics(
        y_true,
        final_predictions,
    )

    metrics["Model"] = "Two-stage XGBoost"
    metrics["Features"] = X.shape[1]
    metrics["Feature_Reduction_%"] = (
        (70 - X.shape[1]) / 70 * 100
    )
    metrics["Prediction_Time_Seconds"] = total_time

    print()
    print("Final Two-stage Results:")
    print(
        f"Accuracy        : {metrics['Accuracy']:.6f}"
    )
    print(
        f"Macro Precision : {metrics['Macro_Precision']:.6f}"
    )
    print(
        f"Macro Recall    : {metrics['Macro_Recall']:.6f}"
    )
    print(
        f"Macro F1        : {metrics['Macro_F1']:.6f}"
    )
    print(
        f"Weighted F1     : {metrics['Weighted_F1']:.6f}"
    )
    print(
        f"Errors          : {metrics['Errors']:,}"
    )
    print(
        f"Total prediction time : {total_time:.3f} seconds"
    )

    return (
        metrics,
        final_predictions,
        stage1_time,
        stage2_time,
    )


# ============================================================
# PER CLASS METRICS
# ============================================================

def create_per_class_metrics(y_true, y_pred):

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        zero_division=0,
    )

    df = pd.DataFrame({
        "Class": CLASS_ORDER,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Support": support,
    })

    return df


# ============================================================
# ERROR ANALYSIS
# ============================================================

def create_error_analysis(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    error_mask = y_true != y_pred

    true_errors = y_true[error_mask]
    pred_errors = y_pred[error_mask]

    if len(true_errors) == 0:
        return pd.DataFrame(
            columns=[
                "True_Class",
                "Predicted_Class",
                "Errors",
                "Percentage_of_Errors",
            ]
        )

    error_df = pd.DataFrame({
        "True_Class": true_errors,
        "Predicted_Class": pred_errors,
    })

    grouped = (
        error_df
        .groupby(
            ["True_Class", "Predicted_Class"]
        )
        .size()
        .reset_index(name="Errors")
    )

    grouped = grouped.sort_values(
        "Errors",
        ascending=False,
    )

    total_errors = grouped["Errors"].sum()

    grouped["Percentage_of_Errors"] = (
        grouped["Errors"] / total_errors * 100
    )

    return grouped


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    output_path,
):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
    )

    fig_width = 14
    fig_height = 12

    plt.figure(
        figsize=(fig_width, fig_height)
    )

    plt.imshow(cm)

    plt.title(
        "Final Two-Stage XGBoost Confusion Matrix"
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")

    plt.xticks(
        range(len(CLASS_ORDER)),
        CLASS_ORDER,
        rotation=90,
    )

    plt.yticks(
        range(len(CLASS_ORDER)),
        CLASS_ORDER,
    )

    # Add values only when useful.
    for i in range(len(CLASS_ORDER)):
        for j in range(len(CLASS_ORDER)):

            value = cm[i, j]

            if value > 0:
                plt.text(
                    j,
                    i,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=7,
                )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"✓ Confusion matrix saved: {output_path}")


# ============================================================
# COMPARISON PLOT
# ============================================================

def save_metric_plot(
    comparison_df,
    metric,
    title,
    filename,
):

    plt.figure(figsize=(10, 6))

    plt.bar(
        comparison_df["Model"],
        comparison_df[metric],
    )

    plt.title(title)
    plt.ylabel(metric.replace("_", " "))

    plt.xticks(
        rotation=20,
        ha="right",
    )

    plt.ylim(0, 1.05)

    plt.tight_layout()

    output_path = RESULT_DIR / filename

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(f"✓ Saved plot: {output_path}")


# ============================================================
# RARE CLASS ANALYSIS
# ============================================================

def create_rare_class_analysis(per_class_df):

    rare_df = per_class_df[
        per_class_df["Support"] <= 10
    ].copy()

    return rare_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 FINAL MODEL EVALUATION")
    print("STEP 16 - CORRECT FINAL EVALUATION")
    print("=" * 70)

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    print_header("CHECKING INPUT FILES")

    required_files = [
        X_TEST_PATH,
        Y_TEST_PATH,
        FEATURE_PATH,
        BASELINE_RF_PATH,
        ID_RF_PATH,
        XGB_PATH,
        STAGE2_PATH,
        STAGE2_ENCODER_PATH,
    ]

    for path in required_files:
        check_file(path)

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    print_header("LOADING TEST DATA")

    print("Loading X_test...")
    X_test = pd.read_csv(X_TEST_PATH)

    print("Loading y_test...")
    y_test_df = pd.read_csv(Y_TEST_PATH)

    print(f"X_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test_df.shape}")

    # --------------------------------------------------------
    # CLEAN LABELS
    # --------------------------------------------------------

    print_header("PREPARING CLEAN TEST LABELS")

    if "Label" not in y_test_df.columns:
        raise ValueError(
            "y_test.csv does not contain a 'Label' column."
        )

    y_true = y_test_df["Label"].map(clean_label).astype(str)

    print(f"Test samples: {len(y_true):,}")
    print(
        f"Number of classes: {y_true.nunique()}"
    )

    print()
    print("Clean labels:")

    for i, label in enumerate(CLASS_ORDER):
        count = int(np.sum(y_true == label))
        print(f"{i:2d} -> {label:<35} {count:,}")

    corrupted = y_true[
        y_true.str.contains("\ufffd", regex=False)
    ]

    if len(corrupted) > 0:
        raise ValueError(
            "Corrupted labels still exist after cleanup."
        )

    print()
    print("✓ No corrupted labels detected.")

    # --------------------------------------------------------
    # LOAD SELECTED FEATURES
    # --------------------------------------------------------

    print_header("LOADING SELECTED FEATURES")

    with open(FEATURE_PATH, "r", encoding="utf-8") as f:
        feature_data = json.load(f)

    selected_features = get_feature_columns(
        feature_data
    )

    print(
        f"Selected features: {len(selected_features)}"
    )

    missing_features = [
        f for f in selected_features
        if f not in X_test.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing selected features: {missing_features}"
        )

    X_selected = X_test[selected_features].copy()

    print(
        f"Reduced X_test shape: {X_selected.shape}"
    )

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    print_header("LOADING MODELS")

    print("Loading Baseline Random Forest...")
    baseline_rf = load_pickle(
        BASELINE_RF_PATH
    )
    print(
        f"✓ Baseline: {type(baseline_rf).__name__}"
    )

    print("Loading IDRandom-Forest...")
    id_rf = load_pickle(ID_RF_PATH)
    print(
        f"✓ IDRandom-Forest: {type(id_rf).__name__}"
    )

    print("Loading XGBoost...")
    xgb_raw = load_pickle(XGB_PATH)

    xgb_model = extract_xgb_model(
        xgb_raw
    )

    print(
        f"✓ XGBoost: {type(xgb_model).__name__}"
    )

    print("Loading Stage 2 XGBoost...")
    stage2_model = load_pickle(
        STAGE2_PATH
    )

    print(
        f"✓ Stage 2: {type(stage2_model).__name__}"
    )

    print("Loading Stage 2 LabelEncoder...")
    stage2_encoder = load_pickle(
        STAGE2_ENCODER_PATH
    )

    print("✓ LabelEncoder loaded")

    # --------------------------------------------------------
    # STAGE 2 CLASSES
    # --------------------------------------------------------

    print()
    print("Stage 2 attack classes:")

    for i, label in enumerate(
        stage2_encoder.classes_
    ):
        print(
            f"{i:2d} -> {clean_label(label)}"
        )

    # --------------------------------------------------------
    # PREPARE X FOR EACH MODEL
    # --------------------------------------------------------

    # Baseline RF was trained on 70 features.
    X_baseline = X_test

    # IDRandom-Forest uses selected 40 features.
    X_idrf = X_selected

    # Single-stage XGBoost uses selected 40 features.
    X_xgb = X_selected

    # --------------------------------------------------------
    # BASELINE RF
    # --------------------------------------------------------

    baseline_result, baseline_pred = evaluate_standard_model(
        baseline_rf,
        X_baseline,
        y_true,
        "Baseline Random Forest",
    )

    # --------------------------------------------------------
    # ID RANDOM FOREST
    # --------------------------------------------------------

    idrf_result, idrf_pred = evaluate_standard_model(
        id_rf,
        X_idrf,
        y_true,
        "IDRandom-Forest",
    )

    # --------------------------------------------------------
    # SINGLE-STAGE XGBOOST
    # --------------------------------------------------------

    xgb_result, xgb_pred = evaluate_standard_model(
        xgb_model,
        X_xgb,
        y_true,
        "Single-stage XGBoost",
    )

    # --------------------------------------------------------
    # TWO-STAGE XGBOOST
    # --------------------------------------------------------

    (
        two_stage_result,
        two_stage_pred,
        stage1_time,
        stage2_time,
    ) = evaluate_two_stage(
        xgb_model,
        stage2_model,
        stage2_encoder,
        X_selected,
        y_true,
    )

    # --------------------------------------------------------
    # MASTER COMPARISON
    # --------------------------------------------------------

    print_header("MASTER MODEL COMPARISON")

    comparison_df = pd.DataFrame([
        baseline_result,
        idrf_result,
        xgb_result,
        two_stage_result,
    ])

    column_order = [
        "Model",
        "Features",
        "Feature_Reduction_%",
        "Accuracy",
        "Macro_Precision",
        "Macro_Recall",
        "Macro_F1",
        "Weighted_F1",
        "Errors",
        "Prediction_Time_Seconds",
    ]

    comparison_df = comparison_df[
        column_order
    ]

    print(
        comparison_df.to_string(
            index=False
        )
    )

    comparison_path = (
        RESULT_DIR /
        "final_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    print()
    print(
        f"✓ Saved: {comparison_path}"
    )

    # --------------------------------------------------------
    # FINAL CONFUSION MATRIX
    # --------------------------------------------------------

    print_header("FINAL CONFUSION MATRIX")

    confusion_path = (
        RESULT_DIR /
        "final_two_stage_confusion_matrix.png"
    )

    save_confusion_matrix(
        y_true,
        two_stage_pred,
        confusion_path,
    )

    # --------------------------------------------------------
    # PER CLASS
    # --------------------------------------------------------

    print_header("PER-CLASS PERFORMANCE")

    per_class_df = create_per_class_metrics(
        y_true,
        two_stage_pred,
    )

    print(
        per_class_df.to_string(
            index=False
        )
    )

    per_class_path = (
        RESULT_DIR /
        "final_per_class_metrics.csv"
    )

    per_class_df.to_csv(
        per_class_path,
        index=False,
    )

    print(
        f"\n✓ Saved: {per_class_path}"
    )

    # --------------------------------------------------------
    # RARE CLASSES
    # --------------------------------------------------------

    print_header("RARE CLASS ANALYSIS")

    rare_df = create_rare_class_analysis(
        per_class_df
    )

    print(
        rare_df.to_string(
            index=False
        )
    )

    print()
    print("NOTE:")
    print(
        "Metrics for extremely rare classes should be "
        "interpreted cautiously because very small support "
        "makes precision, recall and F1 statistically unstable."
    )

    rare_path = (
        RESULT_DIR /
        "final_rare_class_analysis.csv"
    )

    rare_df.to_csv(
        rare_path,
        index=False,
    )

    print(
        f"\n✓ Saved: {rare_path}"
    )

    # --------------------------------------------------------
    # ERROR ANALYSIS
    # --------------------------------------------------------

    print_header("ERROR ANALYSIS")

    error_df = create_error_analysis(
        y_true,
        two_stage_pred,
    )

    print()
    print("Top classification errors:")

    if len(error_df) > 0:
        print(
            error_df.head(20).to_string(
                index=False
            )
        )
    else:
        print("No classification errors.")

    error_path = (
        RESULT_DIR /
        "final_error_analysis.csv"
    )

    error_df.to_csv(
        error_path,
        index=False,
    )

    print(
        f"\n✓ Saved: {error_path}"
    )

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    print_header(
        "GENERATING CLASSIFICATION REPORT"
    )

    report = classification_report(
        y_true,
        two_stage_pred,
        labels=CLASS_ORDER,
        target_names=CLASS_ORDER,
        zero_division=0,
    )

    report_path = (
        RESULT_DIR /
        "final_classification_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "CIC-IDS2017 FINAL TWO-STAGE XGBOOST "
            "CLASSIFICATION REPORT\n"
        )

        f.write("=" * 70)
        f.write("\n\n")

        f.write(report)

        f.write("\n\n")
        f.write(
            "Rare-class interpretation note:\n"
        )

        f.write(
            "Classes with very small test support can have "
            "statistically unstable precision, recall and F1 values.\n"
        )

    print(
        f"✓ Saved: {report_path}"
    )

    # --------------------------------------------------------
    # PLOTS
    # --------------------------------------------------------

    print_header(
        "CREATING FINAL COMPARISON PLOTS"
    )

    save_metric_plot(
        comparison_df,
        "Accuracy",
        "Model Accuracy Comparison",
        "final_accuracy_comparison.png",
    )

    save_metric_plot(
        comparison_df,
        "Macro_F1",
        "Model Macro F1 Comparison",
        "final_macro_f1_comparison.png",
    )

    save_metric_plot(
        comparison_df,
        "Macro_Recall",
        "Model Macro Recall Comparison",
        "final_macro_recall_comparison.png",
    )

    save_metric_plot(
        comparison_df,
        "Weighted_F1",
        "Model Weighted F1 Comparison",
        "final_weighted_f1_comparison.png",
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print_header(
        "CREATING FINAL PROJECT REPORT"
    )

    final_report_path = (
        RESULT_DIR /
        "final_evaluation_report.txt"
    )

    best_accuracy = comparison_df.loc[
        comparison_df["Accuracy"].idxmax()
    ]

    best_macro_f1 = comparison_df.loc[
        comparison_df["Macro_F1"].idxmax()
    ]

    best_throughput_model = None

    # Throughput based on prediction time.
    comparison_df["Throughput_samples_per_sec"] = (
        len(X_test) /
        comparison_df["Prediction_Time_Seconds"]
    )

    best_throughput = comparison_df.loc[
        comparison_df[
            "Throughput_samples_per_sec"
        ].idxmax()
    ]

    with open(
        final_report_path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            "CIC-IDS2017 NETWORK INTRUSION DETECTION\n"
        )

        f.write(
            "FINAL MODEL EVALUATION REPORT\n"
        )

        f.write("=" * 70)
        f.write("\n\n")

        f.write("DATASET\n")
        f.write("-" * 70)
        f.write("\n")

        f.write(
            f"Test samples: {len(X_test):,}\n"
        )

        f.write(
            "Dataset: CIC-IDS2017\n"
        )

        f.write(
            f"Original features: {X_test.shape[1]}\n"
        )

        f.write(
            f"Selected features: {len(selected_features)}\n"
        )

        f.write(
            f"Feature reduction: "
            f"{(70-len(selected_features))/70*100:.2f}%\n\n"
        )

        f.write("MODEL COMPARISON\n")
        f.write("-" * 70)
        f.write("\n\n")

        f.write(
            comparison_df.to_string(
                index=False
            )
        )

        f.write("\n\n")

        f.write("FINAL TWO-STAGE PIPELINE\n")
        f.write("-" * 70)
        f.write("\n")

        f.write(
            "Stage 1: 15-class XGBoost used as "
            "BENIGN vs ATTACK gate\n"
        )

        f.write(
            "Class 0 -> BENIGN\n"
        )

        f.write(
            "Classes 1-14 -> ATTACK\n"
        )

        f.write(
            "Stage 2: XGBoost attack classifier\n\n"
        )

        f.write(
            f"Stage 1 time: {stage1_time:.4f} seconds\n"
        )

        f.write(
            f"Stage 2 time: {stage2_time:.4f} seconds\n"
        )

        f.write(
            f"Total time: "
            f"{stage1_time + stage2_time:.4f} seconds\n\n"
        )

        f.write("FINAL TWO-STAGE RESULTS\n")
        f.write("-" * 70)
        f.write("\n")

        f.write(
            f"Accuracy: "
            f"{two_stage_result['Accuracy']:.6f}\n"
        )

        f.write(
            f"Macro Precision: "
            f"{two_stage_result['Macro_Precision']:.6f}\n"
        )

        f.write(
            f"Macro Recall: "
            f"{two_stage_result['Macro_Recall']:.6f}\n"
        )

        f.write(
            f"Macro F1: "
            f"{two_stage_result['Macro_F1']:.6f}\n"
        )

        f.write(
            f"Weighted F1: "
            f"{two_stage_result['Weighted_F1']:.6f}\n"
        )

        f.write(
            f"Errors: "
            f"{two_stage_result['Errors']:,}\n\n"
        )

        f.write("BEST MODELS\n")
        f.write("-" * 70)
        f.write("\n")

        f.write(
            f"Best Accuracy: "
            f"{best_accuracy['Model']} "
            f"({best_accuracy['Accuracy']:.6f})\n"
        )

        f.write(
            f"Best Macro F1: "
            f"{best_macro_f1['Model']} "
            f"({best_macro_f1['Macro_F1']:.6f})\n"
        )

        f.write(
            f"Best Throughput: "
            f"{best_throughput['Model']} "
            f"({best_throughput['Throughput_samples_per_sec']:.2f} "
            f"samples/sec)\n\n"
        )

        f.write("RARE CLASSES\n")
        f.write("-" * 70)
        f.write("\n")

        f.write(
            "Metrics for classes with <=10 samples "
            "should be interpreted cautiously.\n\n"
        )

        f.write(
            rare_df.to_string(
                index=False
            )
        )

        f.write("\n\n")

        f.write("TOP ERROR PAIRS\n")
        f.write("-" * 70)
        f.write("\n\n")

        if len(error_df) > 0:
            f.write(
                error_df.head(20).to_string(
                    index=False
                )
            )
        else:
            f.write("No errors.")

    print(
        f"✓ Final report saved: {final_report_path}"
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL EVALUATION COMPLETED")
    print("=" * 70)

    print()
    print("FEATURE REDUCTION:")
    print(
        f"  Original features : {X_test.shape[1]}"
    )
    print(
        f"  Selected features : {len(selected_features)}"
    )
    print(
        f"  Reduction         : "
        f"{(70-len(selected_features))/70*100:.2f}%"
    )

    print()
    print("FINAL TWO-STAGE XGBOOST:")
    print(
        f"  Accuracy          : "
        f"{two_stage_result['Accuracy']*100:.4f}%"
    )

    print(
        f"  Macro Precision   : "
        f"{two_stage_result['Macro_Precision']*100:.4f}%"
    )

    print(
        f"  Macro Recall      : "
        f"{two_stage_result['Macro_Recall']*100:.4f}%"
    )

    print(
        f"  Macro F1          : "
        f"{two_stage_result['Macro_F1']*100:.4f}%"
    )

    print(
        f"  Weighted F1       : "
        f"{two_stage_result['Weighted_F1']*100:.4f}%"
    )

    print(
        f"  Errors            : "
        f"{two_stage_result['Errors']:,}"
    )

    print()
    print("BEST MODEL:")
    print(
        f"  Accuracy : {best_accuracy['Model']}"
    )
    print(
        f"  Macro F1 : {best_macro_f1['Model']}"
    )

    print()
    print("CREATED:")

    output_files = [
        "final_model_comparison.csv",
        "final_per_class_metrics.csv",
        "final_rare_class_analysis.csv",
        "final_error_analysis.csv",
        "final_classification_report.txt",
        "final_evaluation_report.txt",
        "final_two_stage_confusion_matrix.png",
        "final_accuracy_comparison.png",
        "final_macro_f1_comparison.png",
        "final_macro_recall_comparison.png",
        "final_weighted_f1_comparison.png",
    ]

    for filename in output_files:
        print(
            f"  ✓ {filename}"
        )

    print()
    print("✓ STEP 16 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()