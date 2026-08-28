"""
CIC-IDS2017 TWO-STAGE XGBOOST INFERENCE
STEP 15 - FINAL INFERENCE

Pipeline:
    Raw/processed traffic
          |
          v
    Feature Selection (40)
          |
          v
    Stage 1 XGBoost
    BENIGN vs ATTACK
          |
          +---- BENIGN --------> BENIGN
          |
          +---- ATTACK --------> Stage 2
                                  |
                                  v
                           Attack Type (14)
                                  |
                                  v
                            Final Label

Usage:
    python src/inference/final_predict.py data/processed/X_test_scaled.csv

Output:
    results/<input_name>_predictions.csv
"""

import os
import sys
import json
import time
import pickle
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

FEATURE_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed",
    "selected_features.json"
)

STAGE1_MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "models",
    "xgboost_multiclass.pkl"
)

STAGE2_MODEL_FILE = os.path.join(
    PROJECT_ROOT,
    "models",
    "stage2_xgboost_attack.pkl"
)

STAGE2_ENCODER_FILE = os.path.join(
    PROJECT_ROOT,
    "models",
    "stage2_label_encoder.pkl"
)

RESULTS_DIR = os.path.join(
    PROJECT_ROOT,
    "results"
)


# ============================================================
# LABEL CLEANUP
# ============================================================

LABEL_CLEANUP_MAP = {
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � Sql Injection": "Web Attack - Sql Injection",
    "Web Attack � XSS": "Web Attack - XSS",

    "Web Attack – Brute Force": "Web Attack - Brute Force",
    "Web Attack – Sql Injection": "Web Attack - Sql Injection",
    "Web Attack – XSS": "Web Attack - XSS",

    "Web Attack – Brute Force": "Web Attack - Brute Force",
    "Web Attack – Sql Injection": "Web Attack - Sql Injection",
    "Web Attack – XSS": "Web Attack - XSS",
}


def clean_label(label):
    """
    Clean corrupted label strings.
    """
    if label is None:
        return label

    label = str(label)

    if label in LABEL_CLEANUP_MAP:
        return LABEL_CLEANUP_MAP[label]

    return label


def clean_labels(labels):
    """
    Clean a collection of labels.
    """
    return np.array(
        [clean_label(x) for x in labels],
        dtype=object
    )


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def print_separator(title=None):
    print("-" * 70)

    if title:
        print(title)


def check_file(path, description):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required {description} not found:\n{path}"
        )

    print(f"✓ Found: {path}")


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ============================================================
# MODEL EXTRACTION
# ============================================================

def extract_xgboost_model(obj, model_name):
    """
    Handles models saved either directly as XGBClassifier
    or inside a dictionary.

    Examples supported:

        XGBClassifier

    or:

        {
            "model": XGBClassifier,
            ...
        }
    """

    if hasattr(obj, "predict"):
        return obj

    if isinstance(obj, dict):

        # Preferred key
        if "model" in obj and hasattr(obj["model"], "predict"):
            print(
                f"{model_name} model stored as dictionary."
            )
            print("✓ Using model from dictionary key: 'model'")
            return obj["model"]

        # Search all dictionary values
        for key, value in obj.items():

            if hasattr(value, "predict"):
                print(
                    f"{model_name} model stored as dictionary."
                )
                print(
                    f"✓ Using model from dictionary key: '{key}'"
                )
                return value

    raise TypeError(
        f"Could not extract a usable {model_name} model. "
        f"Loaded object type: {type(obj)}"
    )


# ============================================================
# FEATURE LOADING
# ============================================================

def load_selected_features():
    print_separator()
    print("LOADING SELECTED FEATURES")

    with open(FEATURE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Support several possible JSON formats
    if isinstance(data, list):
        features = data

    elif isinstance(data, dict):

        possible_keys = [
            "selected_features",
            "features",
            "feature_names"
        ]

        features = None

        for key in possible_keys:
            if key in data:
                features = data[key]
                break

        if features is None:
            raise ValueError(
                "Could not find selected feature list "
                "inside selected_features.json"
            )

    else:
        raise ValueError(
            "Unsupported selected_features.json format."
        )

    features = list(features)

    print(f"Selected features: {len(features)}")

    for i, feature in enumerate(features, 1):
        print(f"{i:2d}. {feature}")

    return features


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df, selected_features):

    missing = [
        feature
        for feature in selected_features
        if feature not in df.columns
    ]

    if missing:
        print("\nMissing features:")

        for feature in missing:
            print(f"  ✗ {feature}")

        raise ValueError(
            f"{len(missing)} selected features are missing."
        )

    X = df[selected_features].copy()

    # Ensure numeric
    for column in X.columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # Replace invalid values
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # XGBoost cannot use arbitrary NaN/inf values reliably
    if X.isna().any().any():

        nan_count = int(X.isna().sum().sum())

        print(
            f"WARNING: {nan_count:,} invalid values found."
        )

        X = X.fillna(0.0)

    X = X.astype(np.float32)

    return X


# ============================================================
# STAGE 1 PREDICTION NORMALIZATION
# ============================================================

def normalize_stage1_prediction(
    prediction,
    model=None
):
    """
    Convert Stage 1 prediction into:

        0 = BENIGN
        1 = ATTACK

    Handles:

        0 / 1
        "0" / "1"
        "BENIGN" / "ATTACK"
        "Benign" / "Attack"

    IMPORTANT:
    We inspect the model's classes_ when available.
    """

    # --------------------------------------------------------
    # String prediction
    # --------------------------------------------------------

    if isinstance(prediction, str):

        value = prediction.strip().upper()

        if value in {
            "BENIGN",
            "NORMAL",
            "0"
        }:
            return 0

        if value in {
            "ATTACK",
            "MALICIOUS",
            "INTRUSION",
            "1"
        }:
            return 1

        raise ValueError(
            f"Unknown Stage 1 string prediction: {prediction}"
        )

    # --------------------------------------------------------
    # Numeric prediction
    # --------------------------------------------------------

    try:
        value = int(prediction)
    except Exception:
        raise ValueError(
            f"Could not convert Stage 1 prediction "
            f"to integer: {prediction}"
        )

    # Standard binary encoding
    if value == 0:
        return 0

    if value == 1:
        return 1

    raise ValueError(
        f"Unexpected numeric Stage 1 prediction: {value}"
    )


def get_stage1_prediction_mapping(model):
    """
    Determine how the Stage 1 model encodes classes.

    For the saved multiclass XGBoost model we expect
    the first two classes to represent the binary
    BENIGN / ATTACK task.

    This function is mainly diagnostic.
    """

    print("\nStage 1 model class information:")

    classes = getattr(model, "classes_", None)

    if classes is None:
        print("  classes_: unavailable")
        return None

    print(f"  classes_: {classes}")

    try:
        print(
            f"  number of classes: {len(classes)}"
        )
    except Exception:
        pass

    return classes


# ============================================================
# STAGE 1
# ============================================================

def run_stage1(model, X):
    """
    Stage 1 is BENIGN vs ATTACK.

    IMPORTANT:
    The saved xgboost_multiclass.pkl is a multiclass model.
    Therefore we DO NOT assume that its prediction values
    themselves directly equal BENIGN/ATTACK.

    We determine attack/benign from the model's probability
    output.

    The original model was trained with:
        0 -> BENIGN
        1..14 -> ATTACK CLASSES

    Therefore:
        class 0 = BENIGN
        classes 1..14 = ATTACK
    """

    print_separator()
    print("STAGE 1 - BENIGN vs ATTACK")

    print("Running Stage 1 XGBoost...")

    start = time.perf_counter()

    # --------------------------------------------------------
    # Get probabilities
    # --------------------------------------------------------

    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "Stage 1 model does not provide predict_proba()."
        )

    probabilities = model.predict_proba(X)

    probabilities = np.asarray(
        probabilities
    )

    print(
        f"Stage 1 probability shape: "
        f"{probabilities.shape}"
    )

    # --------------------------------------------------------
    # Determine class mapping
    # --------------------------------------------------------

    classes = getattr(
        model,
        "classes_",
        None
    )

    if classes is not None:
        classes = np.asarray(classes)

        print(
            f"Stage 1 classes: {classes}"
        )

    # --------------------------------------------------------
    # CRITICAL FIX
    #
    # This model has 15 classes:
    #
    # 0 -> BENIGN
    # 1..14 -> ATTACK
    #
    # Therefore:
    #
    # P(BENIGN) = probability of class 0
    #
    # P(ATTACK) = 1 - P(BENIGN)
    #
    # We classify as ATTACK whenever the most
    # probable multiclass class is NOT BENIGN.
    # --------------------------------------------------------

    if probabilities.ndim != 2:
        raise ValueError(
            "Unexpected probability matrix shape: "
            f"{probabilities.shape}"
        )

    if probabilities.shape[1] != 15:
        raise ValueError(
            "Stage 1 model is expected to have "
            f"15 output classes, but returned "
            f"{probabilities.shape[1]}."
        )

    # Multiclass predicted class index
    multiclass_indices = np.argmax(
        probabilities,
        axis=1
    )

    # Class 0 is BENIGN.
    #
    # Every class 1..14 is ATTACK.
    stage1_binary = (
        multiclass_indices != 0
    ).astype(np.int8)

    prediction_time = (
        time.perf_counter() - start
    )

    benign_count = int(
        np.sum(stage1_binary == 0)
    )

    attack_count = int(
        np.sum(stage1_binary == 1)
    )

    print("\nStage 1 completed.")

    print(
        f"Prediction time : "
        f"{prediction_time:.4f} seconds"
    )

    print(
        f"Predicted BENIGN : {benign_count:,}"
    )

    print(
        f"Predicted ATTACK : {attack_count:,}"
    )

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if benign_count + attack_count != len(X):

        raise RuntimeError(
            "Stage 1 prediction count does not "
            "match input sample count."
        )

    # Return also the multiclass predictions because
    # they are useful for debugging.
    return (
        stage1_binary,
        multiclass_indices,
        prediction_time
    )


# ============================================================
# STAGE 2
# ============================================================

def run_stage2(
    model,
    encoder,
    X,
    attack_mask
):
    """
    Stage 2 classifies only samples predicted as ATTACK.

    Returns final attack labels.
    """

    print_separator()
    print("STAGE 2 - ATTACK TYPE")

    attack_indices = np.where(
        attack_mask
    )[0]

    attack_count = len(
        attack_indices
    )

    print(
        f"Samples sent to Stage 2: "
        f"{attack_count:,}"
    )

    if attack_count == 0:

        print(
            "No attack samples detected."
        )

        return (
            np.array([], dtype=object),
            0.0,
            attack_indices
        )

    X_attack = X.iloc[
        attack_indices
    ]

    print(
        "Running Stage 2 XGBoost..."
    )

    start = time.perf_counter()

    raw_predictions = model.predict(
        X_attack
    )

    prediction_time = (
        time.perf_counter() - start
    )

    raw_predictions = np.asarray(
        raw_predictions
    )

    # --------------------------------------------------------
    # Decode Stage 2 predictions
    # --------------------------------------------------------

    try:

        decoded = encoder.inverse_transform(
            raw_predictions.astype(int)
        )

    except Exception:

        decoded = encoder.inverse_transform(
            raw_predictions
        )

    decoded = clean_labels(
        decoded
    )

    print("\nStage 2 completed.")

    print(
        f"Prediction time: "
        f"{prediction_time:.4f} seconds"
    )

    print("\nAttack prediction distribution:")

    distribution = (
        pd.Series(decoded)
        .value_counts()
    )

    for label, count in distribution.items():

        print(
            f"{label:<38} "
            f"{int(count):,}"
        )

    return (
        decoded,
        prediction_time,
        attack_indices
    )


# ============================================================
# COMPLETE PIPELINE
# ============================================================

def run_pipeline(
    stage1_model,
    stage2_model,
    stage2_encoder,
    X
):

    # --------------------------------------------------------
    # Stage 1
    # --------------------------------------------------------

    (
        stage1_binary,
        stage1_multiclass,
        stage1_time
    ) = run_stage1(
        stage1_model,
        X
    )

    attack_mask = (
        stage1_binary == 1
    )

    # --------------------------------------------------------
    # Stage 2
    # --------------------------------------------------------

    (
        attack_predictions,
        stage2_time,
        attack_indices
    ) = run_stage2(
        stage2_model,
        stage2_encoder,
        X,
        attack_mask
    )

    # --------------------------------------------------------
    # Final labels
    # --------------------------------------------------------

    final_predictions = np.empty(
        len(X),
        dtype=object
    )

    # Default every sample to BENIGN
    final_predictions[:] = "BENIGN"

    # Insert Stage 2 predictions
    if len(attack_indices) > 0:

        final_predictions[
            attack_indices
        ] = attack_predictions

    final_predictions = clean_labels(
        final_predictions
    )

    return (
        final_predictions,
        stage1_binary,
        stage1_multiclass,
        stage1_time,
        stage2_time
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_predictions(
    input_df,
    predictions,
    output_path
):

    result = input_df.copy()

    result["Prediction"] = predictions

    # Binary prediction
    result["Binary_Prediction"] = np.where(
        result["Prediction"].eq("BENIGN"),
        0,
        1
    )

    # Clean labels one final time
    result["Prediction"] = clean_labels(
        result["Prediction"].values
    )

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    result.to_csv(
        output_path,
        index=False
    )

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 TWO-STAGE XGBOOST")
    print("STEP 15 - FINAL INFERENCE")
    print("=" * 70)

    # --------------------------------------------------------
    # Input argument
    # --------------------------------------------------------

    if len(sys.argv) < 2:

        print(
            "\nUsage:"
        )

        print(
            "python "
            "src/inference/final_predict.py "
            "<input_csv>"
        )

        print(
            "\nExample:"
        )

        print(
            "python "
            "src/inference/final_predict.py "
            "data/processed/X_test_scaled.csv"
        )

        sys.exit(1)

    input_file = sys.argv[1]

    if not os.path.isabs(input_file):

        input_file = os.path.join(
            PROJECT_ROOT,
            input_file
        )

    input_file = os.path.abspath(
        input_file
    )

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    print_separator()
    print("CHECKING MODEL FILES")

    check_file(
        FEATURE_FILE,
        "selected features file"
    )

    check_file(
        STAGE1_MODEL_FILE,
        "Stage 1 model"
    )

    check_file(
        STAGE2_MODEL_FILE,
        "Stage 2 model"
    )

    check_file(
        STAGE2_ENCODER_FILE,
        "Stage 2 label encoder"
    )

    check_file(
        input_file,
        "input traffic file"
    )

    # --------------------------------------------------------
    # Load features
    # --------------------------------------------------------

    selected_features = (
        load_selected_features()
    )

    # --------------------------------------------------------
    # Load Stage 1
    # --------------------------------------------------------

    print_separator()
    print("LOADING STAGE 1 XGBOOST")

    stage1_object = load_pickle(
        STAGE1_MODEL_FILE
    )

    stage1_model = extract_xgboost_model(
        stage1_object,
        "Stage 1 XGBoost"
    )

    print(
        f"✓ Stage 1 XGBoost: "
        f"{type(stage1_model).__name__}"
    )

    get_stage1_prediction_mapping(
        stage1_model
    )

    # --------------------------------------------------------
    # Load Stage 2
    # --------------------------------------------------------

    print_separator()
    print("LOADING STAGE 2 XGBOOST")

    stage2_object = load_pickle(
        STAGE2_MODEL_FILE
    )

    stage2_model = extract_xgboost_model(
        stage2_object,
        "Stage 2 XGBoost"
    )

    print(
        f"✓ Stage 2 XGBoost loaded: "
        f"{type(stage2_model).__name__}"
    )

    # --------------------------------------------------------
    # Load encoder
    # --------------------------------------------------------

    print_separator()
    print("LOADING STAGE 2 LABEL ENCODER")

    stage2_encoder = load_pickle(
        STAGE2_ENCODER_FILE
    )

    print(
        "✓ LabelEncoder loaded"
    )

    if hasattr(
        stage2_encoder,
        "classes_"
    ):

        print(
            "\nStage 2 attack classes:"
        )

        for i, label in enumerate(
            stage2_encoder.classes_
        ):

            print(
                f"{i:2d} -> "
                f"{clean_label(label)}"
            )

    # --------------------------------------------------------
    # Load input
    # --------------------------------------------------------

    print_separator()
    print("LOADING INPUT TRAFFIC")

    print(
        f"Input file: {input_file}"
    )

    start_loading = time.perf_counter()

    df = pd.read_csv(
        input_file
    )

    loading_time = (
        time.perf_counter()
        - start_loading
    )

    print(
        f"Rows loaded: "
        f"{len(df):,}"
    )

    print(
        f"Columns: "
        f"{len(df.columns)}"
    )

    print(
        f"Loading time: "
        f"{loading_time:.4f} seconds"
    )

    # --------------------------------------------------------
    # Prepare features
    # --------------------------------------------------------

    print_separator()
    print("PREPARING FEATURES")

    print(
        f"Original columns : "
        f"{len(df.columns)}"
    )

    print(
        f"Selected features: "
        f"{len(selected_features)}"
    )

    X = prepare_features(
        df,
        selected_features
    )

    print(
        f"Feature matrix   : "
        f"{X.shape}"
    )

    # --------------------------------------------------------
    # Complete pipeline
    # --------------------------------------------------------

    (
        predictions,
        stage1_binary,
        stage1_multiclass,
        stage1_time,
        stage2_time
    ) = run_pipeline(
        stage1_model,
        stage2_model,
        stage2_encoder,
        X
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    print_separator()
    print("SAVING PREDICTIONS")

    input_name = os.path.splitext(
        os.path.basename(input_file)
    )[0]

    output_file = os.path.join(
        RESULTS_DIR,
        f"{input_name}_predictions.csv"
    )

    result = save_predictions(
        df,
        predictions,
        output_file
    )

    print(
        "✓ Results saved to:"
    )

    print(
        f"  {output_file}"
    )

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    total_samples = len(
        predictions
    )

    benign_count = int(
        np.sum(
            predictions == "BENIGN"
        )
    )

    attack_count = (
        total_samples
        - benign_count
    )

    total_prediction_time = (
        stage1_time
        + stage2_time
    )

    if total_prediction_time > 0:

        throughput = (
            total_samples
            / total_prediction_time
        )

    else:

        throughput = 0

    print_separator()
    print("FINAL INFERENCE SUMMARY")

    print()

    print(
        f"Total samples : "
        f"{total_samples:,}"
    )

    print(
        f"BENIGN        : "
        f"{benign_count:,} "
        f"({benign_count / total_samples * 100:.2f}%)"
    )

    print(
        f"ATTACK        : "
        f"{attack_count:,} "
        f"({attack_count / total_samples * 100:.2f}%)"
    )

    print()

    print("Timing:")

    print(
        f"Stage 1 time  : "
        f"{stage1_time:.4f} seconds"
    )

    print(
        f"Stage 2 time  : "
        f"{stage2_time:.4f} seconds"
    )

    print(
        f"Total inference: "
        f"{total_prediction_time:.4f} seconds"
    )

    print(
        f"Throughput    : "
        f"{throughput:,.2f} samples/sec"
    )

    print()

    print("Prediction distribution:")

    distribution = (
        pd.Series(predictions)
        .value_counts()
    )

    for label, count in distribution.items():

        print(
            f"{label:<38}"
            f"{int(count):,}"
        )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print()
    print_separator()
    print("FINAL VALIDATION")

    if len(predictions) != len(df):

        raise RuntimeError(
            "Prediction count does not match "
            "input row count."
        )

    corrupted = [
        label
        for label in pd.Series(
            predictions
        ).unique()
        if "�" in str(label)
    ]

    if corrupted:

        raise RuntimeError(
            "Corrupted labels remain: "
            f"{corrupted}"
        )

    print(
        "✓ Prediction count matches input rows"
    )

    print(
        "✓ No corrupted labels found"
    )

    print(
        "✓ Stage 1 + Stage 2 pipeline completed"
    )

    print()
    print("=" * 70)
    print("FINAL INFERENCE COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()