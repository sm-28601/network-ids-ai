"""
CIC-IDS2017 Network Intrusion Detection
Inference / Prediction Script

Pipeline:
    Input CSV
        ↓
    Feature preparation
        ↓
    StandardScaler
        ↓
    Binary Random Forest
        ↓
    BENIGN / ATTACK
        ↓
    Multi-class Random Forest
        ↓
    Attack type
        ↓
    Prediction results CSV
"""

import os
import sys
import pickle
import warnings
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

SCALER_PATH = DATA_DIR / "scaler.pkl"
BINARY_MODEL_PATH = MODEL_DIR / "binary_random_forest.pkl"
MULTICLASS_MODEL_PATH = MODEL_DIR / "multiclass_random_forest.pkl"

DEFAULT_INPUT = DATA_DIR / "test.csv"
OUTPUT_PATH = RESULTS_DIR / "prediction_results.csv"


# Ignore sklearn feature-name warnings because we explicitly
# restore the feature names before prediction.
warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names"
)


# Global objects
scaler = None
binary_model = None
multiclass_model = None
feature_names = None


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def print_section(title):
    print()
    print("-" * 70)
    print(title)
    print("-" * 70)


def load_pickle_safely(path):
    """
    Load pickle/joblib-compatible files.

    First tries joblib because sklearn objects are commonly
    stored using joblib. Falls back to standard pickle.
    """

    # Try joblib first
    try:
        import joblib

        try:
            return joblib.load(path)
        except Exception:
            pass

    except ImportError:
        pass

    # Fallback to pickle
    try:
        with open(path, "rb") as f:
            return pickle.load(f)

    except Exception as e:
        raise RuntimeError(
            f"\nCould not load file:\n{path}\n\n"
            f"Original error:\n{e}\n\n"
            "The file may be corrupted or saved using an "
            "incompatible serialization method."
        )


# ============================================================
# CHECK FILES
# ============================================================

def check_files():

    print("=" * 70)
    print("CIC-IDS2017 NETWORK INTRUSION DETECTION")
    print("=" * 70)

    print_section("CHECKING MODEL FILES")

    required_files = [
        SCALER_PATH,
        BINARY_MODEL_PATH,
        MULTICLASS_MODEL_PATH,
    ]

    for file_path in required_files:

        if file_path.exists():

            print(f"✓ Found: {file_path}")

        else:

            print(f"✗ Missing: {file_path}")

            raise FileNotFoundError(
                f"Required file not found:\n{file_path}"
            )


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():

    global scaler
    global binary_model
    global multiclass_model
    global feature_names

    print_section("LOADING MODELS")

    # --------------------------------------------------------
    # Load scaler
    # --------------------------------------------------------

    try:

        scaler = load_pickle_safely(SCALER_PATH)

        print("✓ Scaler loaded successfully")

    except Exception as e:

        print("✗ Failed to load scaler")

        raise e

    # --------------------------------------------------------
    # Load binary model
    # --------------------------------------------------------

    binary_model = load_pickle_safely(BINARY_MODEL_PATH)

    print("✓ Binary Random Forest loaded successfully")

    # --------------------------------------------------------
    # Load multiclass model
    # --------------------------------------------------------

    multiclass_model = load_pickle_safely(MULTICLASS_MODEL_PATH)

    print("✓ Multi-class Random Forest loaded successfully")

    # --------------------------------------------------------
    # Get feature names
    # --------------------------------------------------------

    print_section("LOADING FEATURE INFORMATION")

    # Best option:
    # Random Forest stores feature_names_in_ when trained
    # using a pandas DataFrame.

    if hasattr(binary_model, "feature_names_in_"):

        feature_names = list(binary_model.feature_names_in_)

        print(
            f"Number of features found: {len(feature_names)}"
        )

    elif hasattr(multiclass_model, "feature_names_in_"):

        feature_names = list(multiclass_model.feature_names_in_)

        print(
            f"Number of features found: {len(feature_names)}"
        )

    elif hasattr(scaler, "feature_names_in_"):

        feature_names = list(scaler.feature_names_in_)

        print(
            f"Number of features found: {len(feature_names)}"
        )

    else:

        raise RuntimeError(
            "Could not determine feature names from scaler "
            "or trained models."
        )

    # Verify number of features
    if len(feature_names) != 70:

        raise RuntimeError(
            f"Expected 70 features but found "
            f"{len(feature_names)} features."
        )


# ============================================================
# LOAD INPUT DATA
# ============================================================

def load_input_data(input_path):

    print_section("LOADING INPUT DATA")

    input_path = Path(input_path)

    if not input_path.exists():

        raise FileNotFoundError(
            f"Input file not found:\n{input_path}"
        )

    print(f"Input file: {input_path}")

    df = pd.read_csv(input_path)

    print(f"Rows loaded: {len(df):,}")
    print(f"Columns found: {len(df.columns)}")

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    print_section("PREPARING FEATURES")

    data = df.copy()

    # --------------------------------------------------------
    # Remove labels if they exist
    # --------------------------------------------------------

    label_columns = [
        "Label",
        "Binary_Label"
    ]

    for column in label_columns:

        if column in data.columns:

            data = data.drop(columns=[column])

            print(f"Removed label column: {column}")

    # --------------------------------------------------------
    # Check required features
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in feature_names
        if feature not in data.columns
    ]

    if missing_features:

        print("\nMissing required features:")

        for feature in missing_features:

            print(f"  - {feature}")

        raise ValueError(
            f"\nInput dataset is missing "
            f"{len(missing_features)} required features."
        )

    # --------------------------------------------------------
    # Keep EXACT feature order used during training
    # --------------------------------------------------------

    data = data[feature_names]

    # --------------------------------------------------------
    # Convert to numeric
    # --------------------------------------------------------

    print("Converting features to numeric...")

    for column in feature_names:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Handle invalid values
    # --------------------------------------------------------

    if data.isna().any().any():

        nan_count = data.isna().sum().sum()

        print(
            f"⚠ Found {nan_count:,} invalid numeric values."
        )

        print("Replacing invalid values with 0.")

        data = data.fillna(0)

    # --------------------------------------------------------
    # Handle infinite values
    # --------------------------------------------------------

    data = data.replace(
        [np.inf, -np.inf],
        0
    )

    print("✓ Features prepared successfully")

    print(
        f"Feature matrix shape: {data.shape}"
    )

    return data


# ============================================================
# SCALE FEATURES
# ============================================================

def scale_features(X):

    print_section("SCALING FEATURES")

    # IMPORTANT:
    # Use the SAME scaler fitted during training.
    # Never fit the scaler again during inference.

    X_scaled = scaler.transform(X)

    # Convert result back into DataFrame with feature names.
    # This prevents sklearn's feature-name warning.

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=feature_names,
        index=X.index
    )

    print("✓ Features scaled successfully")

    print(
        f"Scaled shape: {X_scaled.shape}"
    )

    return X_scaled


# ============================================================
# BINARY PREDICTION
# ============================================================

def binary_prediction(X_scaled):

    print_section("BINARY CLASSIFICATION")

    print("Running binary Random Forest...")

    predictions = binary_model.predict(X_scaled)

    probabilities = binary_model.predict_proba(X_scaled)

    print("✓ Binary predictions generated")

    # --------------------------------------------------------
    # Convert numeric labels to readable labels
    # --------------------------------------------------------

    binary_labels = np.where(
        predictions == 0,
        "BENIGN",
        "ATTACK"
    )

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    confidence = np.max(
        probabilities,
        axis=1
    )

    benign_count = np.sum(
        binary_labels == "BENIGN"
    )

    attack_count = np.sum(
        binary_labels == "ATTACK"
    )

    print(
        f"BENIGN predictions: {benign_count:,}"
    )

    print(
        f"ATTACK predictions: {attack_count:,}"
    )

    return binary_labels, confidence


# ============================================================
# MULTI-CLASS PREDICTION
# ============================================================

def multiclass_prediction(X_scaled, binary_labels):

    print_section("MULTI-CLASS CLASSIFICATION")

    # Only classify samples that binary model marked as ATTACK.

    attack_indices = np.where(
        binary_labels == "ATTACK"
    )[0]

    print(
        f"Classifying {len(attack_indices):,} "
        "attack samples..."
    )

    # Create default results
    attack_types = np.full(
        len(X_scaled),
        "BENIGN",
        dtype=object
    )

    attack_confidence = np.zeros(
        len(X_scaled),
        dtype=float
    )

    # --------------------------------------------------------
    # If no attacks were detected
    # --------------------------------------------------------

    if len(attack_indices) == 0:

        print("No attack samples detected.")

        return attack_types, attack_confidence

    # --------------------------------------------------------
    # Extract attack samples
    # --------------------------------------------------------

    X_attack = X_scaled.iloc[
        attack_indices
    ]

    # --------------------------------------------------------
    # Predict attack type
    # --------------------------------------------------------

    predictions = multiclass_model.predict(
        X_attack
    )

    probabilities = multiclass_model.predict_proba(
        X_attack
    )

    confidence = np.max(
        probabilities,
        axis=1
    )

    # --------------------------------------------------------
    # Store predictions
    # --------------------------------------------------------

    attack_types[attack_indices] = predictions

    attack_confidence[attack_indices] = confidence

    print("✓ Multi-class predictions generated")

    return attack_types, attack_confidence


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(
    binary_labels,
    binary_confidence,
    attack_types,
    attack_confidence
):

    print()
    print("=" * 70)
    print("PREDICTION RESULTS")
    print("=" * 70)

    total_samples = len(binary_labels)

    benign_count = np.sum(
        binary_labels == "BENIGN"
    )

    attack_count = np.sum(
        binary_labels == "ATTACK"
    )

    print()
    print(
        f"Total samples : {total_samples:,}"
    )

    print(
        f"BENIGN        : {benign_count:,}"
    )

    print(
        f"ATTACK        : {attack_count:,}"
    )

    # --------------------------------------------------------
    # Attack type distribution
    # --------------------------------------------------------

    print_section("ATTACK TYPE DISTRIBUTION")

    attack_mask = (
        binary_labels == "ATTACK"
    )

    if np.any(attack_mask):

        attack_series = pd.Series(
            attack_types[attack_mask]
        )

        counts = attack_series.value_counts()

        total_attacks = len(
            attack_series
        )

        for attack_name, count in counts.items():

            percentage = (
                count / total_attacks
            ) * 100

            print(
                f"{str(attack_name):<38}"
                f"{count:>8,}"
                f" ({percentage:>6.2f}%)"
            )

    else:

        print("No attacks detected.")

    # --------------------------------------------------------
    # Sample predictions
    # --------------------------------------------------------

    print_section("SAMPLE PREDICTIONS")

    sample_count = min(
        20,
        total_samples
    )

    for i in range(sample_count):

        if binary_labels[i] == "BENIGN":

            label = "BENIGN"

            confidence = (
                binary_confidence[i]
            )

        else:

            label = attack_types[i]

            confidence = (
                attack_confidence[i]
            )

        print(
            f"{i + 1:>3}. "
            f"{str(label):<35}"
            f"Confidence: "
            f"{confidence * 100:6.2f}%"
        )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    original_df,
    binary_labels,
    binary_confidence,
    attack_types,
    attack_confidence
):

    print_section("SAVING RESULTS")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Create result DataFrame
    # --------------------------------------------------------

    results = pd.DataFrame()

    # Keep original row index
    results["Row_ID"] = np.arange(
        1,
        len(original_df) + 1
    )

    # Binary result
    results["Binary_Prediction"] = (
        binary_labels
    )

    # Binary confidence
    results["Binary_Confidence"] = (
        binary_confidence
    )

    # Attack type
    results["Attack_Type"] = (
        attack_types
    )

    # Attack confidence
    results["Attack_Confidence"] = (
        attack_confidence
    )

    # --------------------------------------------------------
    # Add original labels if available
    # --------------------------------------------------------

    if "Label" in original_df.columns:

        results["Actual_Label"] = (
            original_df["Label"].values
        )

    if "Binary_Label" in original_df.columns:

        results["Actual_Binary_Label"] = (
            original_df["Binary_Label"].values
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        "✓ Prediction results saved to:"
    )

    print(
        OUTPUT_PATH
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    try:

        # ----------------------------------------------------
        # Input file
        # ----------------------------------------------------

        if len(sys.argv) > 1:

            input_path = Path(
                sys.argv[1]
            )

        else:

            input_path = DEFAULT_INPUT

            print()
            print(
                "No input file specified."
            )

            print(
                f"Using default: {input_path}"
            )

        # ----------------------------------------------------
        # Check model files
        # ----------------------------------------------------

        check_files()

        # ----------------------------------------------------
        # Load models
        # ----------------------------------------------------

        load_models()

        # ----------------------------------------------------
        # Load input
        # ----------------------------------------------------

        original_df = load_input_data(
            input_path
        )

        # ----------------------------------------------------
        # Prepare features
        # ----------------------------------------------------

        X = prepare_features(
            original_df
        )

        # ----------------------------------------------------
        # Scale features
        # ----------------------------------------------------

        X_scaled = scale_features(
            X
        )

        # ----------------------------------------------------
        # Binary prediction
        # ----------------------------------------------------

        (
            binary_labels,
            binary_confidence
        ) = binary_prediction(
            X_scaled
        )

        # ----------------------------------------------------
        # Multi-class prediction
        # ----------------------------------------------------

        (
            attack_types,
            attack_confidence
        ) = multiclass_prediction(
            X_scaled,
            binary_labels
        )

        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        display_results(
            binary_labels,
            binary_confidence,
            attack_types,
            attack_confidence
        )

        # ----------------------------------------------------
        # Save
        # ----------------------------------------------------

        save_results(
            original_df,
            binary_labels,
            binary_confidence,
            attack_types,
            attack_confidence
        )

        # ----------------------------------------------------
        # Final message
        # ----------------------------------------------------

        print()
        print("=" * 70)
        print("INFERENCE COMPLETED")
        print("=" * 70)

        print()
        print(
            "✓ Network traffic successfully classified."
        )

        print(
            "✓ Binary classification completed."
        )

        print(
            "✓ Multi-class attack classification completed."
        )

        print(
            "✓ Prediction results saved."
        )

    except Exception as e:

        print()
        print("=" * 70)
        print("INFERENCE FAILED")
        print("=" * 70)

        print()
        print(
            f"Error: {e}"
        )

        raise


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()