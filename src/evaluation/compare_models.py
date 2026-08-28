"""
CIC-IDS2017 MODEL COMPARISON
STEP 11 - FINAL MODEL BENCHMARK

Compares:
1. Baseline Random Forest - 70 features
2. IDRandom-Forest - 40 features
3. XGBoost - 40 features

Outputs:
- results/model_comparison.csv
- results/model_comparison_report.txt
- results/model_comparison.png
"""

import os
import pickle
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

X_TEST_PATH = os.path.join(DATA_DIR, "X_test_scaled.csv")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.csv")

SELECTED_FEATURES_PATH = os.path.join(
    DATA_DIR, "selected_features.json"
)

RF_MODEL_PATH = os.path.join(
    MODEL_DIR, "multiclass_random_forest.pkl"
)

IDRF_MODEL_PATH = os.path.join(
    MODEL_DIR, "id_random_forest.pkl"
)

XGB_MODEL_PATH = os.path.join(
    MODEL_DIR, "xgboost_multiclass.pkl"
)

os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

BENCHMARK_SAMPLES = 10000
BENCHMARK_REPEATS = 10


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def separator(title=None):
    print()
    print("-" * 70)

    if title:
        print(title)
        print("-" * 70)


def check_file(path, description):
    if not os.path.exists(path):
        print(f"✗ Missing: {path}")
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    print(f"✓ Found: {path}")


# ============================================================
# LOAD PICKLE MODEL
# ============================================================

def load_model(path, model_name):
    print(f"Loading {model_name}...")

    with open(path, "rb") as f:
        obj = pickle.load(f)

    # XGBoost file contains metadata dictionary.
    if isinstance(obj, dict):

        if "model" in obj:
            model = obj["model"]

        else:
            raise ValueError(
                f"{model_name} pickle is a dictionary, "
                f"but no 'model' key was found."
            )

    else:
        model = obj

    print(
        f"✓ {model_name} loaded: "
        f"{type(model).__name__}"
    )

    return model


# ============================================================
# LOAD SELECTED FEATURES
# ============================================================

def load_selected_features():

    with open(SELECTED_FEATURES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Support different JSON structures.
    if isinstance(data, list):
        features = data

    elif isinstance(data, dict):

        if "selected_features" in data:
            features = data["selected_features"]

        elif "features" in data:
            features = data["features"]

        else:
            raise ValueError(
                "selected_features.json does not contain "
                "'selected_features' or 'features'."
            )

    else:
        raise ValueError(
            "Invalid selected_features.json format."
        )

    return features


# ============================================================
# PREPARE LABELS
# ============================================================

def prepare_labels(y_test):

    if "Label" in y_test.columns:
        labels = y_test["Label"].astype(str)

    else:
        labels = y_test.iloc[:, 0].astype(str)

    return labels


# ============================================================
# GET MODEL CLASSES
# ============================================================

def get_class_mapping(model):

    if hasattr(model, "classes_"):
        classes = model.classes_

        # XGBoost usually has numerical classes.
        return classes

    return None


# ============================================================
# ENCODE LABELS
# ============================================================

def create_label_mapping(labels, models):

    # Get all actual string labels.
    unique_labels = sorted(labels.unique())

    mapping = {
        label: index
        for index, label in enumerate(unique_labels)
    }

    return mapping


def encode_labels(labels, mapping):

    encoded = labels.map(mapping)

    if encoded.isna().any():
        unknown = labels[encoded.isna()].unique()

        raise ValueError(
            f"Unknown labels found: {unknown}"
        )

    return encoded.to_numpy(dtype=np.int32)


# ============================================================
# ALIGN MODEL PREDICTIONS
# ============================================================

def convert_predictions_to_labels(
    predictions,
    model,
    label_mapping
):

    reverse_mapping = {
        value: key
        for key, value in label_mapping.items()
    }

    converted = []

    model_classes = getattr(
        model,
        "classes_",
        None
    )

    for prediction in predictions:

        try:
            pred_value = int(prediction)
        except Exception:
            pred_value = prediction

        # Numerical class ID.
        if pred_value in reverse_mapping:
            converted.append(
                reverse_mapping[pred_value]
            )

        # String prediction.
        elif str(prediction) in label_mapping:
            converted.append(
                str(prediction)
            )

        # Model class mapping.
        elif (
            model_classes is not None
            and pred_value < len(model_classes)
        ):

            model_class = model_classes[pred_value]

            if int(model_class) in reverse_mapping:
                converted.append(
                    reverse_mapping[int(model_class)]
                )
            else:
                converted.append(str(model_class))

        else:
            converted.append(str(prediction))

    return np.array(converted)


# ============================================================
# PREDICTION FUNCTION
# ============================================================

def predict_model(
    model,
    X,
    model_name
):

    print(
        f"Running predictions for {model_name}..."
    )

    start = time.perf_counter()

    predictions = model.predict(X)

    elapsed = time.perf_counter() - start

    print(
        f"✓ {model_name} prediction completed "
        f"in {elapsed:.3f} seconds"
    )

    return predictions, elapsed


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    y_true,
    predictions
):

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        predictions,
        average="weighted",
        zero_division=0
    )

    errors = int(
        np.sum(y_true != predictions)
    )

    return {
        "Accuracy": accuracy,
        "Macro_Precision": precision,
        "Macro_Recall": recall,
        "Macro_F1": macro_f1,
        "Weighted_F1": weighted_f1,
        "Errors": errors
    }


# ============================================================
# LATENCY BENCHMARK
# ============================================================

def benchmark_latency(
    model,
    X,
    model_name
):

    print()
    print(f"Benchmarking {model_name} latency...")
    print(
        f"Samples per run: {BENCHMARK_SAMPLES}"
    )
    print(
        f"Timed runs: {BENCHMARK_REPEATS}"
    )

    sample_size = min(
        BENCHMARK_SAMPLES,
        len(X)
    )

    X_sample = X.iloc[:sample_size]

    # Warm-up
    model.predict(X_sample)

    times = []

    for i in range(BENCHMARK_REPEATS):

        start = time.perf_counter()

        model.predict(X_sample)

        elapsed = time.perf_counter() - start

        times.append(elapsed)

        print(
            f"  Run {i + 1:02d}: "
            f"{elapsed * 1000:.3f} ms"
        )

    times = np.array(times)

    median_time = np.median(times)
    mean_time = np.mean(times)

    latency_per_sample = (
        median_time / sample_size
    )

    throughput = (
        sample_size / median_time
    )

    print()
    print(
        f"Median batch time : "
        f"{median_time * 1000:.3f} ms"
    )

    print(
        f"Mean batch time   : "
        f"{mean_time * 1000:.3f} ms"
    )

    print(
        f"Per-sample latency: "
        f"{latency_per_sample * 1000:.6f} ms"
    )

    print(
        f"Throughput        : "
        f"{throughput:.2f} samples/sec"
    )

    return {
        "Latency_ms_per_10000": median_time * 1000,
        "Latency_ms_per_sample":
            latency_per_sample * 1000,
        "Throughput_samples_per_sec":
            throughput
    }


# ============================================================
# MODEL SIZE
# ============================================================

def get_model_size(path):

    size_bytes = os.path.getsize(path)

    size_mb = (
        size_bytes /
        (1024 * 1024)
    )

    return size_mb


# ============================================================
# TRAINING TIME FROM METADATA
# ============================================================

def get_training_time(path):

    try:

        with open(path, "rb") as f:
            obj = pickle.load(f)

        if isinstance(obj, dict):

            if "training_time_seconds" in obj:
                return float(
                    obj["training_time_seconds"]
                )

    except Exception:
        pass

    return np.nan


# ============================================================
# FEATURE COUNT
# ============================================================

def get_feature_count(model, default):

    if hasattr(model, "n_features_in_"):
        return int(
            model.n_features_in_
        )

    return default


# ============================================================
# CREATE BAR CHART
# ============================================================

def create_comparison_plot(df):

    models = df["Model"].tolist()

    metrics = [
        ("Accuracy", "Accuracy"),
        ("Macro_F1", "Macro F1"),
        ("Macro_Recall", "Macro Recall")
    ]

    for column, title in metrics:

        plt.figure(figsize=(10, 6))

        values = df[column].values

        bars = plt.bar(
            models,
            values
        )

        plt.title(
            f"Model Comparison - {title}"
        )

        plt.ylabel(title)

        plt.ylim(
            max(0, min(values) - 0.05),
            1.01
        )

        plt.xticks(
            rotation=15
        )

        for bar, value in zip(
            bars,
            values
        ):

            plt.text(
                bar.get_x() +
                bar.get_width() / 2,
                bar.get_height(),
                f"{value:.4f}",
                ha="center",
                va="bottom"
            )

        plt.tight_layout()

        filename = (
            f"model_comparison_"
            f"{column.lower()}.png"
        )

        output_path = os.path.join(
            RESULT_DIR,
            filename
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"✓ Saved plot: {output_path}"
        )


# ============================================================
# CREATE EFFICIENCY PLOT
# ============================================================

def create_efficiency_plot(df):

    plt.figure(figsize=(10, 6))

    models = df["Model"].tolist()

    throughput = df[
        "Throughput_samples_per_sec"
    ].values

    bars = plt.bar(
        models,
        throughput
    )

    plt.title(
        "Model Throughput Comparison"
    )

    plt.ylabel(
        "Samples per second"
    )

    plt.xticks(
        rotation=15
    )

    for bar, value in zip(
        bars,
        throughput
    ):

        plt.text(
            bar.get_x() +
            bar.get_width() / 2,
            bar.get_height(),
            f"{value:,.0f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    output_path = os.path.join(
        RESULT_DIR,
        "model_comparison_throughput.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"✓ Saved plot: {output_path}"
    )


# ============================================================
# REPORT
# ============================================================

def create_report(df):

    report_path = os.path.join(
        RESULT_DIR,
        "model_comparison_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "CIC-IDS2017 MODEL COMPARISON REPORT\n"
        )

        f.write(
            "=" * 70 + "\n\n"
        )

        f.write(
            "Models compared:\n"
        )

        f.write(
            "1. Baseline Random Forest\n"
        )

        f.write(
            "2. IDRandom-Forest\n"
        )

        f.write(
            "3. XGBoost\n\n"
        )

        f.write(
            "FINAL COMPARISON\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        f.write(
            df.to_string(
                index=False
            )
        )

        f.write("\n\n")

        # Best models
        best_accuracy = df.loc[
            df["Accuracy"].idxmax()
        ]

        best_macro_f1 = df.loc[
            df["Macro_F1"].idxmax()
        ]

        best_recall = df.loc[
            df["Macro_Recall"].idxmax()
        ]

        best_throughput = df.loc[
            df[
                "Throughput_samples_per_sec"
            ].idxmax()
        ]

        smallest_model = df.loc[
            df["Model_Size_MB"].idxmin()
        ]

        f.write(
            "BEST RESULTS\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        f.write(
            f"Best Accuracy : "
            f"{best_accuracy['Model']} "
            f"({best_accuracy['Accuracy']:.4f})\n"
        )

        f.write(
            f"Best Macro F1 : "
            f"{best_macro_f1['Model']} "
            f"({best_macro_f1['Macro_F1']:.4f})\n"
        )

        f.write(
            f"Best Macro Recall : "
            f"{best_recall['Model']} "
            f"({best_recall['Macro_Recall']:.4f})\n"
        )

        f.write(
            f"Best Throughput : "
            f"{best_throughput['Model']} "
            f"({best_throughput['Throughput_samples_per_sec']:.2f} samples/sec)\n"
        )

        f.write(
            f"Smallest Model : "
            f"{smallest_model['Model']} "
            f"({smallest_model['Model_Size_MB']:.2f} MB)\n"
        )

        f.write("\n")

        f.write(
            "INTERPRETATION\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        f.write(
            "The comparison evaluates both detection "
            "performance and computational efficiency.\n"
        )

        f.write(
            "The model with the highest Macro F1 provides "
            "the strongest balanced performance across "
            "the 15 attack classes.\n"
        )

        f.write(
            "Throughput and latency indicate inference "
            "efficiency for deployment.\n"
        )

        f.write(
            "Model size indicates storage/memory requirements.\n"
        )

    print(
        f"✓ Report saved to: {report_path}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "CIC-IDS2017 FINAL MODEL COMPARISON"
    )
    print(
        "STEP 11 - RANDOM FOREST vs IDRANDOM-FOREST vs XGBOOST"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    separator("CHECKING INPUT FILES")

    check_file(
        X_TEST_PATH,
        "Test features"
    )

    check_file(
        Y_TEST_PATH,
        "Test labels"
    )

    check_file(
        RF_MODEL_PATH,
        "Random Forest"
    )

    check_file(
        IDRF_MODEL_PATH,
        "IDRandom-Forest"
    )

    check_file(
        XGB_MODEL_PATH,
        "XGBoost"
    )

    check_file(
        SELECTED_FEATURES_PATH,
        "Selected features"
    )

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    separator("LOADING TEST DATA")

    print("Loading X_test...")

    X_test = pd.read_csv(
        X_TEST_PATH
    )

    print("Loading y_test...")

    y_test_df = pd.read_csv(
        Y_TEST_PATH
    )

    print(
        f"X_test shape: {X_test.shape}"
    )

    print(
        f"y_test shape: {y_test_df.shape}"
    )

    # --------------------------------------------------------
    # LABELS
    # --------------------------------------------------------

    separator("PREPARING TEST LABELS")

    y_labels = prepare_labels(
        y_test_df
    )

    print(
        f"Test samples: {len(y_labels):,}"
    )

    print(
        f"Number of classes: "
        f"{y_labels.nunique()}"
    )

    # --------------------------------------------------------
    # SELECTED FEATURES
    # --------------------------------------------------------

    separator("LOADING SELECTED FEATURES")

    selected_features = (
        load_selected_features()
    )

    print(
        f"Selected features: "
        f"{len(selected_features)}"
    )

    missing = [
        feature
        for feature in selected_features
        if feature not in X_test.columns
    ]

    if missing:

        raise ValueError(
            "Missing selected features:\n"
            + "\n".join(missing)
        )

    X_test_reduced = X_test[
        selected_features
    ].copy()

    print(
        f"Reduced X_test shape: "
        f"{X_test_reduced.shape}"
    )

    # --------------------------------------------------------
    # LABEL MAPPING
    # --------------------------------------------------------

    label_mapping = create_label_mapping(
        y_labels,
        []
    )

    print()
    print("Label mapping:")

    for label, index in label_mapping.items():
        print(
            f"  {index:2d} -> {label}"
        )

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    separator("LOADING MODELS")

    rf_model = load_model(
        RF_MODEL_PATH,
        "Baseline Random Forest"
    )

    idrf_model = load_model(
        IDRF_MODEL_PATH,
        "IDRandom-Forest"
    )

    xgb_model = load_model(
        XGB_MODEL_PATH,
        "XGBoost"
    )

    # --------------------------------------------------------
    # PREPARE MODEL DATA
    # --------------------------------------------------------

    print()
    print(
        "Preparing model inputs..."
    )

    X_rf = X_test

    X_idrf = X_test_reduced

    X_xgb = X_test_reduced

    # Make sure numerical data is clean.
    X_rf = X_rf.apply(
        pd.to_numeric,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    X_idrf = X_idrf.apply(
        pd.to_numeric,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    X_xgb = X_xgb.apply(
        pd.to_numeric,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    y_true = y_labels.to_numpy()

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    results = []

    # ========================================================
    # 1. BASELINE RANDOM FOREST
    # ========================================================

    separator(
        "1. BASELINE RANDOM FOREST"
    )

    print(
        "Features: 70"
    )

    rf_predictions_raw, rf_prediction_time = (
        predict_model(
            rf_model,
            X_rf,
            "Baseline Random Forest"
        )
    )

    rf_predictions = (
        convert_predictions_to_labels(
            rf_predictions_raw,
            rf_model,
            label_mapping
        )
    )

    rf_metrics = calculate_metrics(
        y_true,
        rf_predictions
    )

    rf_latency = benchmark_latency(
        rf_model,
        X_rf,
        "Baseline Random Forest"
    )

    rf_size = get_model_size(
        RF_MODEL_PATH
    )

    rf_training_time = get_training_time(
        RF_MODEL_PATH
    )

    rf_features = get_feature_count(
        rf_model,
        70
    )

    results.append({
        "Model": "Baseline Random Forest",
        "Features": rf_features,
        "Feature_Reduction_%": 0.0,
        **rf_metrics,
        "Training_Time_Seconds":
            rf_training_time,
        **rf_latency,
        "Model_Size_MB":
            rf_size
    })

    # ========================================================
    # 2. IDRANDOM-FOREST
    # ========================================================

    separator(
        "2. IDRANDOM-FOREST"
    )

    print(
        f"Features: {len(selected_features)}"
    )

    idrf_predictions_raw, idrf_prediction_time = (
        predict_model(
            idrf_model,
            X_idrf,
            "IDRandom-Forest"
        )
    )

    idrf_predictions = (
        convert_predictions_to_labels(
            idrf_predictions_raw,
            idrf_model,
            label_mapping
        )
    )

    idrf_metrics = calculate_metrics(
        y_true,
        idrf_predictions
    )

    idrf_latency = benchmark_latency(
        idrf_model,
        X_idrf,
        "IDRandom-Forest"
    )

    idrf_size = get_model_size(
        IDRF_MODEL_PATH
    )

    idrf_training_time = get_training_time(
        IDRF_MODEL_PATH
    )

    idrf_features = get_feature_count(
        idrf_model,
        len(selected_features)
    )

    feature_reduction = (
        1 -
        idrf_features / rf_features
    ) * 100

    results.append({
        "Model": "IDRandom-Forest",
        "Features": idrf_features,
        "Feature_Reduction_%":
            feature_reduction,
        **idrf_metrics,
        "Training_Time_Seconds":
            idrf_training_time,
        **idrf_latency,
        "Model_Size_MB":
            idrf_size
    })

    # ========================================================
    # 3. XGBOOST
    # ========================================================

    separator(
        "3. XGBOOST"
    )

    print(
        f"Features: {len(selected_features)}"
    )

    xgb_predictions_raw, xgb_prediction_time = (
        predict_model(
            xgb_model,
            X_xgb,
            "XGBoost"
        )
    )

    xgb_predictions = (
        convert_predictions_to_labels(
            xgb_predictions_raw,
            xgb_model,
            label_mapping
        )
    )

    xgb_metrics = calculate_metrics(
        y_true,
        xgb_predictions
    )

    xgb_latency = benchmark_latency(
        xgb_model,
        X_xgb,
        "XGBoost"
    )

    xgb_size = get_model_size(
        XGB_MODEL_PATH
    )

    xgb_training_time = get_training_time(
        XGB_MODEL_PATH
    )

    xgb_features = get_feature_count(
        xgb_model,
        len(selected_features)
    )

    results.append({
        "Model": "XGBoost",
        "Features": xgb_features,
        "Feature_Reduction_%":
            feature_reduction,
        **xgb_metrics,
        "Training_Time_Seconds":
            xgb_training_time,
        **xgb_latency,
        "Model_Size_MB":
            xgb_size
    })

    # ========================================================
    # FINAL DATAFRAME
    # ========================================================

    separator(
        "FINAL MODEL COMPARISON"
    )

    df = pd.DataFrame(
        results
    )

    pd.set_option(
        "display.max_columns",
        None
    )

    pd.set_option(
        "display.width",
        200
    )

    print(
        df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # BEST MODEL
    # --------------------------------------------------------

    print()
    print(
        "=" * 70
    )

    best_f1_index = df[
        "Macro_F1"
    ].idxmax()

    best_f1_model = df.loc[
        best_f1_index,
        "Model"
    ]

    best_f1 = df.loc[
        best_f1_index,
        "Macro_F1"
    ]

    best_accuracy_index = df[
        "Accuracy"
    ].idxmax()

    best_accuracy_model = df.loc[
        best_accuracy_index,
        "Model"
    ]

    best_accuracy = df.loc[
        best_accuracy_index,
        "Accuracy"
    ]

    best_throughput_index = df[
        "Throughput_samples_per_sec"
    ].idxmax()

    best_throughput_model = df.loc[
        best_throughput_index,
        "Model"
    ]

    best_throughput = df.loc[
        best_throughput_index,
        "Throughput_samples_per_sec"
    ]

    print(
        "BEST MODEL RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        f"Best Macro F1 : "
        f"{best_f1_model} "
        f"({best_f1:.4f})"
    )

    print(
        f"Best Accuracy : "
        f"{best_accuracy_model} "
        f"({best_accuracy:.4f})"
    )

    print(
        f"Best Throughput : "
        f"{best_throughput_model} "
        f"({best_throughput:,.2f} samples/sec)"
    )

    # ========================================================
    # SAVE CSV
    # ========================================================

    separator(
        "SAVING COMPARISON RESULTS"
    )

    csv_path = os.path.join(
        RESULT_DIR,
        "model_comparison.csv"
    )

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8"
    )

    print(
        f"✓ Comparison saved to:\n"
        f"{csv_path}"
    )

    # ========================================================
    # SAVE REPORT
    # ========================================================

    separator(
        "SAVING COMPARISON REPORT"
    )

    create_report(df)

    # ========================================================
    # CREATE PLOTS
    # ========================================================

    separator(
        "CREATING COMPARISON PLOTS"
    )

    create_comparison_plot(
        df
    )

    create_efficiency_plot(
        df
    )

    # ========================================================
    # FINAL
    # ========================================================

    print()
    print("=" * 70)

    print(
        "MODEL COMPARISON COMPLETED"
    )

    print("=" * 70)

    print()
    print(
        "Models compared:"
    )

    print(
        "  ✓ Baseline Random Forest"
    )

    print(
        "  ✓ IDRandom-Forest"
    )

    print(
        "  ✓ XGBoost"
    )

    print()
    print(
        "Created:"
    )

    print(
        "  ✓ results/model_comparison.csv"
    )

    print(
        "  ✓ results/model_comparison_report.txt"
    )

    print(
        "  ✓ results/model_comparison_accuracy.png"
    )

    print(
        "  ✓ results/model_comparison_macro_f1.png"
    )

    print(
        "  ✓ results/model_comparison_macro_recall.png"
    )

    print(
        "  ✓ results/model_comparison_throughput.png"
    )

    print()
    print(
        f"🏆 Best Macro F1: "
        f"{best_f1_model}"
    )

    print(
        f"🏆 Best Accuracy: "
        f"{best_accuracy_model}"
    )

    print()
    print(
        "✓ Step 11 completed successfully."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()