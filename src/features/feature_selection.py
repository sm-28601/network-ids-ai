"""
CIC-IDS2017 FEATURE SELECTION
IDRandom-Forest - Step 9A

Methods:
1. Random Forest feature importance
2. Mutual Information
3. Combined normalized ranking
4. 95% cumulative importance selection
5. Minimum 20 / maximum 40 selected features

Outputs:
    data/processed/selected_features.json
    data/processed/feature_ranking.csv
"""

import os
import json
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_classif

warnings.filterwarnings("ignore")


# ======================================================================
# CONFIGURATION
# ======================================================================

TRAIN_FILE = "data/processed/X_train_scaled.csv"
Y_TRAIN_FILE = "data/processed/y_train.csv"
MODEL_FILE = "models/multiclass_random_forest.pkl"

OUTPUT_FEATURES = "data/processed/selected_features.json"
OUTPUT_RANKING = "data/processed/feature_ranking.csv"

SAMPLE_SIZE = 100_000

TARGET_CUMULATIVE_IMPORTANCE = 0.95

MIN_FEATURES = 20
MAX_FEATURES = 40

RANDOM_STATE = 42


# ======================================================================
# HELPER FUNCTIONS
# ======================================================================

def print_section(title):
    print()
    print("-" * 70)
    print(title)
    print("-" * 70)


def check_file(path):
    if not os.path.exists(path):
        print(f"✗ Missing: {path}")
        return False

    print(f"✓ Found: {path}")
    return True


def normalize_scores(scores):
    """
    Min-max normalization.
    Converts scores to range [0, 1].
    """
    scores = np.asarray(scores, dtype=float)

    min_value = np.min(scores)
    max_value = np.max(scores)

    if max_value == min_value:
        return np.ones_like(scores)

    return (scores - min_value) / (max_value - min_value)


# ======================================================================
# MAIN
# ======================================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 FEATURE SELECTION")
    print("IDRandom-Forest - STEP 9A")
    print("=" * 70)

    # ------------------------------------------------------------------
    # CHECK INPUT FILES
    # ------------------------------------------------------------------

    print_section("CHECKING INPUT FILES")

    required_files = [
        TRAIN_FILE,
        Y_TRAIN_FILE,
        MODEL_FILE
    ]

    for file_path in required_files:
        if not check_file(file_path):
            raise FileNotFoundError(
                f"\nRequired file not found: {file_path}"
            )

    # ------------------------------------------------------------------
    # LOAD FEATURE DATA
    # ------------------------------------------------------------------

    print_section("LOADING TRAINING FEATURES")

    print("Loading X_train...")

    X_train = pd.read_csv(TRAIN_FILE)

    print(f"X_train shape: {X_train.shape}")

    feature_names = list(X_train.columns)

    print(f"Number of features: {len(feature_names)}")

    # ------------------------------------------------------------------
    # LOAD LABELS
    # ------------------------------------------------------------------

    print_section("LOADING TRAINING LABELS")

    y_data = pd.read_csv(Y_TRAIN_FILE)

    print(f"y_train shape: {y_data.shape}")

    if "Label" not in y_data.columns:
        raise ValueError(
            "Expected 'Label' column in y_train.csv"
        )

    y_train = y_data["Label"]

    print("Using multi-class Label column.")

    print(f"Number of classes: {y_train.nunique()}")

    # ------------------------------------------------------------------
    # LOAD RANDOM FOREST
    # ------------------------------------------------------------------

    print_section("LOADING EXISTING MULTI-CLASS RANDOM FOREST")

    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)

    print("✓ Multi-class Random Forest loaded successfully")

    if not hasattr(model, "feature_importances_"):
        raise ValueError(
            "Loaded model does not contain feature_importances_."
        )

    rf_importance = model.feature_importances_

    if len(rf_importance) != len(feature_names):
        raise ValueError(
            f"Feature mismatch:\n"
            f"Model features: {len(rf_importance)}\n"
            f"Dataset features: {len(feature_names)}"
        )

    print(f"Model feature importance count: {len(rf_importance)}")

    # ------------------------------------------------------------------
    # RANDOM FOREST IMPORTANCE
    # ------------------------------------------------------------------

    print_section("1. RANDOM FOREST FEATURE IMPORTANCE")

    rf_normalized = normalize_scores(rf_importance)

    rf_df = pd.DataFrame({
        "Feature": feature_names,
        "RF_Importance": rf_importance,
        "RF_Normalized": rf_normalized
    })

    rf_df = rf_df.sort_values(
        "RF_Importance",
        ascending=False
    ).reset_index(drop=True)

    print()
    print("Top 20 Random Forest features:")
    print("-" * 60)

    for _, row in rf_df.head(20).iterrows():
        print(
            f"{row['Feature']:<40} "
            f"{row['RF_Importance']:.6f}"
        )

    # ------------------------------------------------------------------
    # SAMPLE DATA FOR MUTUAL INFORMATION
    # ------------------------------------------------------------------

    print_section("2. PREPARING SAMPLE FOR MUTUAL INFORMATION")

    total_rows = len(X_train)

    sample_size = min(
        SAMPLE_SIZE,
        total_rows
    )

    print(f"Total training rows: {total_rows:,}")
    print(f"Mutual Information sample: {sample_size:,}")

    rng = np.random.RandomState(RANDOM_STATE)

    sample_indices = rng.choice(
        total_rows,
        size=sample_size,
        replace=False
    )

    X_sample = X_train.iloc[sample_indices].copy()
    y_sample = y_train.iloc[sample_indices].copy()

    print("✓ Random sample created")

    # ------------------------------------------------------------------
    # MUTUAL INFORMATION
    # ------------------------------------------------------------------

    print_section("3. CALCULATING MUTUAL INFORMATION")

    print("Calculating Information Gain / Mutual Information...")
    print(
        "This may take some time because "
        f"{sample_size:,} rows are being analyzed."
    )

    start_time = time.time()

    mi_scores = mutual_info_classif(
        X_sample,
        y_sample,
        random_state=RANDOM_STATE,
        n_neighbors=3
    )

    mi_time = time.time() - start_time

    print(
        f"✓ Mutual Information completed "
        f"in {mi_time:.2f} seconds"
    )

    mi_normalized = normalize_scores(mi_scores)

    mi_df = pd.DataFrame({
        "Feature": feature_names,
        "MI_Importance": mi_scores,
        "MI_Normalized": mi_normalized
    })

    mi_df = mi_df.sort_values(
        "MI_Importance",
        ascending=False
    ).reset_index(drop=True)

    print()
    print("Top 20 Mutual Information features:")
    print("-" * 60)

    for _, row in mi_df.head(20).iterrows():
        print(
            f"{row['Feature']:<40} "
            f"{row['MI_Importance']:.6f}"
        )

    # ------------------------------------------------------------------
    # COMBINE RANKINGS
    # ------------------------------------------------------------------

    print_section("4. COMBINING FEATURE RANKINGS")

    print(
        "Combining Random Forest importance "
        "and Mutual Information."
    )

    combined_df = pd.DataFrame({
        "Feature": feature_names,
        "RF_Importance": rf_importance,
        "MI_Importance": mi_scores,
        "RF_Normalized": rf_normalized,
        "MI_Normalized": mi_normalized
    })

    # Equal contribution from both methods
    combined_df["Combined_Score"] = (
        combined_df["RF_Normalized"] +
        combined_df["MI_Normalized"]
    ) / 2.0

    combined_df = combined_df.sort_values(
        "Combined_Score",
        ascending=False
    ).reset_index(drop=True)

    # ------------------------------------------------------------------
    # RANK
    # ------------------------------------------------------------------

    combined_df["Rank"] = (
        np.arange(len(combined_df)) + 1
    )

    # ------------------------------------------------------------------
    # CUMULATIVE IMPORTANCE
    # ------------------------------------------------------------------

    total_score = combined_df["Combined_Score"].sum()

    if total_score == 0:
        raise ValueError(
            "Combined feature importance is zero."
        )

    combined_df["Relative_Importance"] = (
        combined_df["Combined_Score"] /
        total_score
    )

    combined_df["Cumulative_Importance"] = (
        combined_df["Relative_Importance"].cumsum()
    )

    # ------------------------------------------------------------------
    # SELECT FEATURES
    # ------------------------------------------------------------------

    print_section("5. SELECTING FEATURES")

    print(
        f"Target cumulative importance: "
        f"{TARGET_CUMULATIVE_IMPORTANCE * 100:.0f}%"
    )

    print(f"Minimum features: {MIN_FEATURES}")
    print(f"Maximum features: {MAX_FEATURES}")

    # Smallest number reaching target
    target_indices = np.where(
        combined_df["Cumulative_Importance"].values
        >= TARGET_CUMULATIVE_IMPORTANCE
    )[0]

    if len(target_indices) > 0:
        target_count = int(target_indices[0] + 1)
    else:
        target_count = len(combined_df)

    print(
        f"Features required for 95% cumulative importance: "
        f"{target_count}"
    )

    # Apply 20-40 feature constraint
    selected_count = max(
        MIN_FEATURES,
        target_count
    )

    selected_count = min(
        MAX_FEATURES,
        selected_count
    )

    selected_features = (
        combined_df
        .head(selected_count)["Feature"]
        .tolist()
    )

    print()
    print(f"✓ Selected features: {selected_count}")

    # ------------------------------------------------------------------
    # DISPLAY SELECTED FEATURES
    # ------------------------------------------------------------------

    print_section("SELECTED FEATURES")

    for i, feature in enumerate(
        selected_features,
        start=1
    ):
        row = combined_df[
            combined_df["Feature"] == feature
        ].iloc[0]

        print(
            f"{i:2d}. "
            f"{feature:<40} "
            f"Score: {row['Combined_Score']:.6f}"
        )

    # ------------------------------------------------------------------
    # SAVE COMPLETE RANKING
    # ------------------------------------------------------------------

    print_section("6. SAVING FEATURE RANKING")

    os.makedirs(
        os.path.dirname(OUTPUT_RANKING),
        exist_ok=True
    )

    # Put useful columns first
    ranking_columns = [
        "Rank",
        "Feature",
        "RF_Importance",
        "MI_Importance",
        "RF_Normalized",
        "MI_Normalized",
        "Combined_Score",
        "Relative_Importance",
        "Cumulative_Importance"
    ]

    combined_df[ranking_columns].to_csv(
        OUTPUT_RANKING,
        index=False
    )

    print(
        f"✓ Full feature ranking saved to:\n"
        f"{OUTPUT_RANKING}"
    )

    # ------------------------------------------------------------------
    # SAVE SELECTED FEATURES
    # ------------------------------------------------------------------

    print_section("7. SAVING SELECTED FEATURE LIST")

    selected_info = {
        "method": "Random Forest + Mutual Information",
        "target_cumulative_importance": TARGET_CUMULATIVE_IMPORTANCE,
        "minimum_features": MIN_FEATURES,
        "maximum_features": MAX_FEATURES,
        "original_feature_count": len(feature_names),
        "selected_feature_count": len(selected_features),
        "mutual_information_sample_size": sample_size,
        "random_state": RANDOM_STATE,
        "selected_features": selected_features
    }

    with open(
        OUTPUT_FEATURES,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            selected_info,
            f,
            indent=4
        )

    print(
        f"✓ Selected feature list saved to:\n"
        f"{OUTPUT_FEATURES}"
    )

    # ------------------------------------------------------------------
    # FINAL SUMMARY
    # ------------------------------------------------------------------

    print()
    print("=" * 70)
    print("FEATURE SELECTION COMPLETED")
    print("=" * 70)

    print()
    print("Original features:       ", len(feature_names))
    print("Selected features:       ", len(selected_features))
    print(
        "Reduction:                "
        f"{(1 - len(selected_features) / len(feature_names)) * 100:.2f}%"
    )

    final_cumulative = combined_df.iloc[
        len(selected_features) - 1
    ]["Cumulative_Importance"]

    print(
        "Cumulative importance:   "
        f"{final_cumulative:.4f} "
        f"({final_cumulative * 100:.2f}%)"
    )

    print()
    print("Created:")
    print(f"  ✓ {OUTPUT_FEATURES}")
    print(f"  ✓ {OUTPUT_RANKING}")

    print()
    print("Next step:")
    print("  Run:")
    print("  python src/models/id_random_forest.py")

    print()
    print("✓ IDRandom-Forest feature selection completed successfully.")


# ======================================================================
# ENTRY POINT
# ======================================================================

if __name__ == "__main__":
    main()