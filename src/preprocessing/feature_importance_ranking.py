"""
CIC-IDS2017 + UNSW-NB15
FEATURE IMPORTANCE RANKING

Ranks the 14 cross-dataset aligned features using
Random Forest feature importance.

Input:
    data/processed/aligned_normalized/cic_normalized_X.csv
    data/processed/aligned_normalized/unsw_normalized_X.csv
    data/processed/aligned/cic_aligned_y.csv
    data/processed/aligned/unsw_aligned_y.csv

Output:
    results/feature_selection/
        feature_importance_ranking.csv
        feature_importance_summary.json
"""

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ALIGNED_NORMALIZED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aligned_normalized"
)

ALIGNED_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aligned"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "feature_selection"
)


# ============================================================
# INPUT FILES
# ============================================================

CIC_X_PATH = (
    ALIGNED_NORMALIZED_DIR
    / "cic_normalized_X.csv"
)

UNSW_X_PATH = (
    ALIGNED_NORMALIZED_DIR
    / "unsw_normalized_X.csv"
)

CIC_Y_PATH = (
    ALIGNED_DIR
    / "cic_aligned_y.csv"
)

UNSW_Y_PATH = (
    ALIGNED_DIR
    / "unsw_aligned_y.csv"
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42

# Use a reproducible sample for feature ranking.
# This avoids unnecessarily training on 4+ million rows.
MAX_SAMPLES_PER_DATASET = 100_000

TEST_SIZE = 0.20

N_ESTIMATORS = 200

N_JOBS = -1


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def print_section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    print(f"✓ {path}")


def load_features(path, dataset_name):
    print()
    print(f"Loading {dataset_name} features:")
    print(path)

    start = time.time()

    df = pd.read_csv(path)

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")
    print(f"Load time: {time.time() - start:.2f} seconds")

    return df


def load_labels(path, dataset_name):
    print()
    print(f"Loading {dataset_name} labels:")
    print(path)

    df = pd.read_csv(path)

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")

    return df


# ============================================================
# LABEL PREPARATION
# ============================================================

def prepare_binary_label(df, dataset_name):
    """
    Prepare binary labels for cross-dataset feature importance.

    CIC:
        BENIGN -> 0
        Any other attack category -> 1

    UNSW:
        0 -> 0
        1 -> 1

    Handles both textual and numeric labels.
    """

    print()
    print(f"Preparing {dataset_name} labels")

    print("Available columns:")
    for col in df.columns:
        print(f"  - {col}")

    # --------------------------------------------------------
    # FIND LABEL COLUMN
    # --------------------------------------------------------

    if "Binary_Label" in df.columns:
        target = df["Binary_Label"].copy()

    elif "binary_label" in df.columns:
        target = df["binary_label"].copy()

    elif "label" in df.columns:
        target = df["label"].copy()

    elif "Label" in df.columns:
        target = df["Label"].copy()

    elif "attack_cat" in df.columns:
        target = df["attack_cat"].copy()

    else:
        raise ValueError(
            f"Could not find a label column in {dataset_name}."
        )

    # --------------------------------------------------------
    # CLEAN STRING VALUES
    # --------------------------------------------------------

    target = target.astype(str).str.strip()

    # --------------------------------------------------------
    # CASE 1: ALREADY BINARY NUMERIC
    # --------------------------------------------------------

    numeric_target = pd.to_numeric(
        target,
        errors="coerce"
    )

    numeric_valid = numeric_target.notna().all()

    if numeric_valid:

        unique_values = set(
            numeric_target.astype(int).unique()
        )

        if unique_values.issubset({0, 1}):

            target = numeric_target.astype(int)

            print("Detected binary numeric labels.")

        else:

            raise ValueError(
                f"{dataset_name} contains numeric labels "
                f"outside {{0, 1}}: {unique_values}"
            )

    # --------------------------------------------------------
    # CASE 2: TEXT LABELS
    # --------------------------------------------------------

    else:

        print(
            "Detected categorical/text labels."
        )

        # CIC-IDS2017:
        # BENIGN = normal
        # everything else = attack

        normal_values = {
            "BENIGN",
            "Normal",
            "normal",
            "0",
            "0.0",
        }

        target = target.apply(
            lambda value:
                0
                if value in normal_values
                else 1
        )

        target = target.astype(int)

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    if target.isna().any():

        raise ValueError(
            f"{dataset_name} contains missing labels "
            "after conversion."
        )

    unique_values = set(target.unique())

    if not unique_values.issubset({0, 1}):

        raise ValueError(
            f"{dataset_name} contains invalid binary "
            f"labels: {unique_values}"
        )

    print()
    print("Final binary target distribution:")
    print(
        target.value_counts()
        .sort_index()
    )

    print()
    print(
        "Label mapping:"
    )

    if not numeric_valid:
        print(
            "  Normal / BENIGN -> 0"
        )
        print(
            "  Attack categories -> 1"
        )

    return target


# ============================================================
# SAMPLE DATA
# ============================================================

def sample_dataset(X, y, dataset_name):
    """
    Take a reproducible stratified sample.
    """

    print()
    print(f"Sampling {dataset_name}")

    n = len(X)

    if n <= MAX_SAMPLES_PER_DATASET:
        print(f"Using all {n:,} rows.")
        return X.copy(), y.copy()

    # Stratified sampling using train_test_split.
    X_sample, _, y_sample, _ = train_test_split(
        X,
        y,
        train_size=MAX_SAMPLES_PER_DATASET,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print(
        f"Original rows : {n:,}\n"
        f"Sample rows   : {len(X_sample):,}"
    )

    return X_sample, y_sample


# ============================================================
# VALIDATION
# ============================================================

def validate_datasets(cic_X, cic_y, unsw_X, unsw_y):

    print_section("DATASET VALIDATION")

    if len(cic_X) != len(cic_y):
        raise ValueError(
            "CIC X/y length mismatch."
        )

    if len(unsw_X) != len(unsw_y):
        raise ValueError(
            "UNSW X/y length mismatch."
        )

    print("✓ CIC X/y lengths match")
    print("✓ UNSW X/y lengths match")

    if list(cic_X.columns) != list(unsw_X.columns):
        raise ValueError(
            "CIC and UNSW feature columns do not match."
        )

    print(
        f"✓ Both datasets contain "
        f"{len(cic_X.columns)} identical features"
    )

    if cic_X.isna().any().any():
        raise ValueError(
            "CIC dataset contains missing values."
        )

    if unsw_X.isna().any().any():
        raise ValueError(
            "UNSW dataset contains missing values."
        )

    print("✓ CIC contains no missing values")
    print("✓ UNSW contains no missing values")

    if not np.isfinite(cic_X.to_numpy()).all():
        raise ValueError(
            "CIC dataset contains non-finite values."
        )

    if not np.isfinite(unsw_X.to_numpy()).all():
        raise ValueError(
            "UNSW dataset contains non-finite values."
        )

    print("✓ CIC contains only finite values")
    print("✓ UNSW contains only finite values")


# ============================================================
# RANDOM FOREST IMPORTANCE
# ============================================================

def calculate_random_forest_importance(X, y):

    print_section(
        "RANDOM FOREST FEATURE IMPORTANCE"
    )

    print("Training Random Forest...")
    print(f"Estimators : {N_ESTIMATORS}")
    print(f"Random state: {RANDOM_STATE}")
    print(f"Jobs       : {N_JOBS}")

    start = time.time()

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        class_weight="balanced_subsample",
        max_features="sqrt",
    )

    model.fit(X, y)

    elapsed = time.time() - start

    print(
        f"Training completed in {elapsed:.2f} seconds"
    )

    importance = model.feature_importances_

    result = pd.DataFrame({
        "feature": X.columns,
        "random_forest_importance": importance,
    })

    result = result.sort_values(
        "random_forest_importance",
        ascending=False
    ).reset_index(drop=True)

    # Rank starts at 1.
    result["rf_rank"] = (
        np.arange(len(result)) + 1
    )

    # Percentage contribution.
    total = result[
        "random_forest_importance"
    ].sum()

    if total > 0:
        result["importance_percent"] = (
            result["random_forest_importance"]
            / total
            * 100
        )
    else:
        result["importance_percent"] = 0.0

    return model, result, elapsed


# ============================================================
# PERMUTATION IMPORTANCE
# ============================================================

def calculate_permutation_importance(model, X_test, y_test):

    print_section(
        "PERMUTATION FEATURE IMPORTANCE"
    )

    print("Calculating permutation importance...")
    print(
        "This may take some time because "
        "multiple feature permutations are evaluated."
    )

    start = time.time()

    permutation = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        scoring="f1",
    )

    elapsed = time.time() - start
    
    print(
        f"Permutation importance completed "
        f"in {elapsed:.2f} seconds"
    )

    result = pd.DataFrame({
        "feature": X_test.columns,
        "permutation_mean":
            permutation.importances_mean,
        "permutation_std":
            permutation.importances_std,
    })

    result = result.sort_values(
        "permutation_mean",
        ascending=False
    ).reset_index(drop=True)

    result["permutation_rank"] = (
        np.arange(len(result)) + 1
    )

    print(
        f"Permutation importance completed "
        f"in {elapsed:.2f} seconds"
    )

    return result, elapsed


# ============================================================
# COMBINE RANKINGS
# ============================================================

def combine_rankings(rf_result, permutation_result):

    print_section(
        "COMBINING FEATURE IMPORTANCE RESULTS"
    )

    result = rf_result.merge(
        permutation_result,
        on="feature",
        how="inner",
    )

    # Average rank from both methods.
    result["combined_rank"] = (
        result["rf_rank"]
        + result["permutation_rank"]
    ) / 2

    result = result.sort_values(
        "combined_rank",
        ascending=True
    ).reset_index(drop=True)

    result["final_rank"] = (
        np.arange(len(result)) + 1
    )

    # Assign a simple importance category.
    def importance_category(rank):

        if rank <= 5:
            return "High"

        elif rank <= 10:
            return "Medium"

        return "Low"

    result["importance_category"] = (
        result["final_rank"]
        .apply(importance_category)
    )

    return result


# ============================================================
# PRINT FINAL RANKING
# ============================================================

def print_ranking(result):

    print_section(
        "FINAL FEATURE IMPORTANCE RANKING"
    )

    print(
        f"{'Rank':<6}"
        f"{'Feature':<38}"
        f"{'RF Importance':<18}"
        f"{'Permutation':<16}"
        f"{'Category'}"
    )

    print("-" * 100)

    for _, row in result.iterrows():

        print(
            f"{int(row['final_rank']):<6}"
            f"{row['feature']:<38}"
            f"{row['random_forest_importance']:<18.6f}"
            f"{row['permutation_mean']:<16.6f}"
            f"{row['importance_category']}"
        )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(result, metadata):

    print_section("SAVING FEATURE IMPORTANCE RESULTS")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        RESULTS_DIR
        / "feature_importance_ranking.csv"
    )

    json_path = (
        RESULTS_DIR
        / "feature_importance_summary.json"
    )

    result.to_csv(
        csv_path,
        index=False
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    print(f"✓ {csv_path}")
    print(f"✓ {json_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 + UNSW-NB15")
    print("FEATURE IMPORTANCE RANKING")
    print("=" * 70)

    print()
    print("Project root:")
    print(PROJECT_ROOT)

    print()
    print("Normalized aligned directory:")
    print(ALIGNED_NORMALIZED_DIR)

    print()
    print("Results directory:")
    print(RESULTS_DIR)

    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    print_section("CHECKING INPUT FILES")

    check_file(CIC_X_PATH)
    check_file(UNSW_X_PATH)
    check_file(CIC_Y_PATH)
    check_file(UNSW_Y_PATH)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    print_section("LOADING DATASETS")

    cic_X = load_features(
        CIC_X_PATH,
        "CIC-IDS2017"
    )

    unsw_X = load_features(
        UNSW_X_PATH,
        "UNSW-NB15"
    )

    cic_y_df = load_labels(
        CIC_Y_PATH,
        "CIC-IDS2017"
    )

    unsw_y_df = load_labels(
        UNSW_Y_PATH,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # PREPARE LABELS
    # --------------------------------------------------------

    print_section("PREPARING LABELS")

    cic_y = prepare_binary_label(
        cic_y_df,
        "CIC-IDS2017"
    )

    unsw_y = prepare_binary_label(
        unsw_y_df,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    validate_datasets(
        cic_X,
        cic_y,
        unsw_X,
        unsw_y
    )

    # --------------------------------------------------------
    # SAMPLE
    # --------------------------------------------------------

    print_section(
        "CREATING REPRODUCIBLE SAMPLES"
    )

    cic_X_sample, cic_y_sample = sample_dataset(
        cic_X,
        cic_y,
        "CIC-IDS2017"
    )

    unsw_X_sample, unsw_y_sample = sample_dataset(
        unsw_X,
        unsw_y,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # COMBINE DATASETS
    # --------------------------------------------------------

    print_section(
        "COMBINING CIC + UNSW"
    )

    X = pd.concat(
        [
            cic_X_sample,
            unsw_X_sample,
        ],
        axis=0,
        ignore_index=True
    )

    y = pd.concat(
        [
            cic_y_sample,
            unsw_y_sample,
        ],
        axis=0,
        ignore_index=True
    )

    print(
        f"Combined X shape: {X.shape}"
    )

    print(
        f"Combined y shape: {y.shape}"
    )

    print()
    print("Combined label distribution:")
    print(y.value_counts().sort_index())

    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    print_section(
        "TRAIN / TEST SPLIT"
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=RANDOM_STATE,
        )
    )

    print(
        f"Training samples : {len(X_train):,}"
    )

    print(
        f"Testing samples  : {len(X_test):,}"
    )

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    model, rf_result, rf_time = (
        calculate_random_forest_importance(
            X_train,
            y_train
        )
    )

    # --------------------------------------------------------
    # PERMUTATION IMPORTANCE
    # --------------------------------------------------------

    permutation_result, permutation_time = (
        calculate_permutation_importance(
            model,
            X_test,
            y_test
        )
    )

    # --------------------------------------------------------
    # COMBINE
    # --------------------------------------------------------

    final_result = combine_rankings(
        rf_result,
        permutation_result
    )

    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print_ranking(final_result)

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    metadata = {

        "project": "CIC-IDS2017 + UNSW-NB15",

        "method": {
            "primary": "Random Forest feature importance",
            "secondary":
                "Permutation importance",
            "combined_ranking":
                "Average rank of Random Forest and permutation importance",
        },

        "random_state": RANDOM_STATE,

        "random_forest": {
            "n_estimators": N_ESTIMATORS,
            "class_weight":
                "balanced_subsample",
            "max_features": "sqrt",
            "n_jobs": N_JOBS,
        },

        "permutation_importance": {
            "n_repeats": 5,
            "scoring": "f1",
            "random_state": RANDOM_STATE,
        },

        "sampling": {
            "max_samples_per_dataset":
                MAX_SAMPLES_PER_DATASET,
            "cic_samples":
                int(len(cic_X_sample)),
            "unsw_samples":
                int(len(unsw_X_sample)),
        },

        "dataset": {
            "combined_samples":
                int(len(X)),
            "features":
                int(len(X.columns)),
            "cic_original_rows":
                int(len(cic_X)),
            "unsw_original_rows":
                int(len(unsw_X)),
        },

        "training": {
            "train_samples":
                int(len(X_train)),
            "test_samples":
                int(len(X_test)),
            "test_size":
                TEST_SIZE,
        },

        "timing_seconds": {
            "random_forest":
                round(rf_time, 3),
            "permutation_importance":
                round(permutation_time, 3),
        },

        "top_features":
            final_result[
                [
                    "final_rank",
                    "feature",
                    "random_forest_importance",
                    "permutation_mean",
                    "importance_category",
                ]
            ].head(10).to_dict(
                orient="records"
            ),
    }

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    save_results(
        final_result,
        metadata
    )

    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print_section(
        "FEATURE IMPORTANCE RANKING COMPLETED"
    )

    print(
        f"Features ranked: {len(final_result)}"
    )

    print()
    print("Top 5 features:")

    for _, row in final_result.head(5).iterrows():

        print(
            f"  {int(row['final_rank'])}. "
            f"{row['feature']}"
        )

    print()
    print("Generated files:")

    print(
        f"✓ {RESULTS_DIR / 'feature_importance_ranking.csv'}"
    )

    print(
        f"✓ {RESULTS_DIR / 'feature_importance_summary.json'}"
    )

    print()
    print("NEXT STEP:")
    print(
        "Use the feature importance ranking "
        "to select the final cross-dataset "
        "feature subset."
    )


if __name__ == "__main__":
    main()