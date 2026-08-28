"""
Aligned Dataset Feature Importance Ranking
--------------------------------------------

Ranks the 14 cross-dataset aligned features using:

1. Random Forest feature importance
2. Mutual Information (Information Gain)

Datasets:
    CIC-IDS2017
    UNSW-NB15

Purpose:
    Identify important features for the IDRandom-Forest
    feature-pruning stage.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aligned_normalized"
)

UNSW_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aligned"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "feature_selection"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FILE PATHS
# ============================================================

CIC_X_PATH = DATA_DIR / "cic_normalized_X.csv"
UNSW_X_PATH = DATA_DIR / "unsw_normalized_X.csv"

CIC_Y_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aligned"
    / "cic_aligned_y.csv"
)

UNSW_Y_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "aligned"
    / "unsw_aligned_y.csv"
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42

# We don't need millions of rows for feature ranking.
# A reproducible sample makes this step much faster.
SAMPLE_SIZE = 100_000

N_ESTIMATORS = 100


# ============================================================
# HELPER
# ============================================================

def load_sample(
    x_path,
    y_path,
    dataset_name
):

    print("\n" + "-" * 70)
    print(f"LOADING {dataset_name}")
    print("-" * 70)

    print(f"X: {x_path}")
    print(f"y: {y_path}")

    X = pd.read_csv(x_path)
    y = pd.read_csv(y_path)

    print(f"Rows loaded: {len(X):,}")
    print(f"Features   : {len(X.columns)}")

    # --------------------------------------------------------
    # Determine target column
    # --------------------------------------------------------

    target_candidates = [
        "Binary_Label",
        "label",
        "Label"
    ]

    target_column = None

    for column in target_candidates:

        if column in y.columns:
            target_column = column
            break

    if target_column is None:

        raise ValueError(
            f"{dataset_name}: Could not find target column."
        )

    print(f"Target column: {target_column}")

    y = y[target_column]

    # --------------------------------------------------------
    # Convert target to binary
    # --------------------------------------------------------

    if y.dtype == object:

        y = (
            y.astype(str)
            .str.strip()
            .str.lower()
            .map(
                lambda value:
                0 if value in ["benign", "normal", "0"]
                else 1
            )
        )

    else:

        y = pd.to_numeric(
            y,
            errors="coerce"
        )

        y = (
            y > 0
        ).astype(int)

    # --------------------------------------------------------
    # Remove invalid rows
    # --------------------------------------------------------

    valid_mask = (
        y.notna()
        & X.notna().all(axis=1)
    )

    X = X.loc[valid_mask].reset_index(drop=True)
    y = y.loc[valid_mask].reset_index(drop=True)

    # --------------------------------------------------------
    # Reproducible sampling
    # --------------------------------------------------------

    if len(X) > SAMPLE_SIZE:

        sample_indices = (
            np.random.RandomState(
                RANDOM_STATE
            )
            .choice(
                len(X),
                size=SAMPLE_SIZE,
                replace=False
            )
        )

        X = X.iloc[sample_indices]
        y = y.iloc[sample_indices]

        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)

    print(f"Sample size : {len(X):,}")

    print("\nClass distribution:")

    print(
        y.value_counts()
        .sort_index()
        .to_string()
    )

    return X, y


# ============================================================
# RANDOM FOREST IMPORTANCE
# ============================================================

def random_forest_importance(
    X,
    y
):

    print("\n" + "=" * 70)
    print("RANDOM FOREST FEATURE IMPORTANCE")
    print("=" * 70)

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample"
    )

    print("\nTraining Random Forest...")

    model.fit(
        X,
        y
    )

    importance = (
        model.feature_importances_
    )

    result = pd.DataFrame(
        {
            "feature": X.columns,
            "random_forest_importance": importance
        }
    )

    result = result.sort_values(
        "random_forest_importance",
        ascending=False
    ).reset_index(drop=True)

    result["rf_rank"] = (
        result.index + 1
    )

    return result


# ============================================================
# MUTUAL INFORMATION
# ============================================================

def mutual_information(
    X,
    y
):

    print("\n" + "=" * 70)
    print("MUTUAL INFORMATION / INFORMATION GAIN")
    print("=" * 70)

    print("\nCalculating mutual information...")

    scores = mutual_info_classif(
        X,
        y,
        random_state=RANDOM_STATE,
        n_neighbors=3
    )

    result = pd.DataFrame(
        {
            "feature": X.columns,
            "mutual_information": scores
        }
    )

    result = result.sort_values(
        "mutual_information",
        ascending=False
    ).reset_index(drop=True)

    result["mi_rank"] = (
        result.index + 1
    )

    return result


# ============================================================
# COMBINE RANKINGS
# ============================================================

def combine_rankings(
    rf_result,
    mi_result
):

    print("\n" + "=" * 70)
    print("COMBINING FEATURE RANKINGS")
    print("=" * 70)

    result = pd.merge(
        rf_result,
        mi_result,
        on="feature",
        how="inner"
    )

    # Average rank
    result["average_rank"] = (
        result["rf_rank"]
        + result["mi_rank"]
    ) / 2

    # Normalize importance scores
    rf_max = result[
        "random_forest_importance"
    ].max()

    mi_max = result[
        "mutual_information"
    ].max()

    if rf_max > 0:

        result["rf_score_normalized"] = (
            result["random_forest_importance"]
            / rf_max
        )

    else:

        result["rf_score_normalized"] = 0

    if mi_max > 0:

        result["mi_score_normalized"] = (
            result["mutual_information"]
            / mi_max
        )

    else:

        result["mi_score_normalized"] = 0

    # Combined score
    result["combined_score"] = (
        0.5 * result["rf_score_normalized"]
        + 0.5 * result["mi_score_normalized"]
    )

    result = result.sort_values(
        "combined_score",
        ascending=False
    ).reset_index(drop=True)

    result["final_rank"] = (
        result.index + 1
    )

    return result


# ============================================================
# PROCESS ONE DATASET
# ============================================================

def process_dataset(
    X,
    y,
    dataset_name
):

    rf_result = random_forest_importance(
        X,
        y
    )

    mi_result = mutual_information(
        X,
        y
    )

    combined = combine_rankings(
        rf_result,
        mi_result
    )

    print("\n" + "-" * 70)
    print(f"{dataset_name} FEATURE RANKING")
    print("-" * 70)

    print(
        combined[
            [
                "final_rank",
                "feature",
                "random_forest_importance",
                "mutual_information",
                "combined_score"
            ]
        ].to_string(
            index=False
        )
    )

    safe_name = (
        dataset_name
        .lower()
        .replace("-", "_")
    )

    output_path = (
        RESULT_DIR
        / f"{safe_name}_feature_importance.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    print(
        f"\n✓ Saved: {output_path}"
    )

    return combined


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 + UNSW-NB15")
    print("FEATURE IMPORTANCE RANKING")
    print("=" * 70)

    print(f"\nProject root:")
    print(PROJECT_ROOT)

    print(f"\nResults directory:")
    print(RESULT_DIR)

    # --------------------------------------------------------
    # Check files
    # --------------------------------------------------------

    required_files = [
        CIC_X_PATH,
        CIC_Y_PATH,
        UNSW_X_PATH,
        UNSW_Y_PATH
    ]

    print("\n" + "=" * 70)
    print("CHECKING INPUT FILES")
    print("=" * 70)

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(
                f"Missing file:\n{path}"
            )

        print(f"✓ {path}")

    # --------------------------------------------------------
    # Load CIC
    # --------------------------------------------------------

    cic_X, cic_y = load_sample(
        CIC_X_PATH,
        CIC_Y_PATH,
        "CIC-IDS2017"
    )

    # --------------------------------------------------------
    # Load UNSW
    # --------------------------------------------------------

    unsw_X, unsw_y = load_sample(
        UNSW_X_PATH,
        UNSW_Y_PATH,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Validate features
    # --------------------------------------------------------

    if list(cic_X.columns) != list(unsw_X.columns):

        raise ValueError(
            "CIC and UNSW feature columns do not match."
        )

    print("\n✓ Feature spaces match")

    # --------------------------------------------------------
    # Feature ranking
    # --------------------------------------------------------

    cic_result = process_dataset(
        cic_X,
        cic_y,
        "CIC-IDS2017"
    )

    unsw_result = process_dataset(
        unsw_X,
        unsw_y,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Cross-dataset ranking
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CROSS-DATASET FEATURE IMPORTANCE")
    print("=" * 70)

    cross = pd.merge(
        cic_result[
            [
                "feature",
                "final_rank",
                "combined_score"
            ]
        ],
        unsw_result[
            [
                "feature",
                "final_rank",
                "combined_score"
            ]
        ],
        on="feature",
        suffixes=(
            "_cic",
            "_unsw"
        )
    )

    cross["average_rank"] = (
        cross["final_rank_cic"]
        + cross["final_rank_unsw"]
    ) / 2

    cross["average_score"] = (
        cross["combined_score_cic"]
        + cross["combined_score_unsw"]
    ) / 2

    cross = cross.sort_values(
        "average_score",
        ascending=False
    ).reset_index(drop=True)

    cross["final_cross_dataset_rank"] = (
        cross.index + 1
    )

    print(
        cross.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save cross-dataset ranking
    # --------------------------------------------------------

    cross_path = (
        RESULT_DIR
        / "cross_dataset_feature_importance.csv"
    )

    cross.to_csv(
        cross_path,
        index=False
    )

    print(
        f"\n✓ Saved: {cross_path}"
    )

    # --------------------------------------------------------
    # Save selected feature candidates
    # --------------------------------------------------------

    # Initial pruning candidates:
    # top 50% = 7 features

    selected = (
        cross
        .head(
            len(cross) // 2
        )
        ["feature"]
        .tolist()
    )

    selected_path = (
        RESULT_DIR
        / "initial_selected_features.json"
    )

    with open(
        selected_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            {
                "method": "RF + Mutual Information",
                "total_features": len(cross),
                "initial_selected_count": len(selected),
                "selected_features": selected
            },
            f,
            indent=4
        )

    print(
        f"✓ Saved: {selected_path}"
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE RANKING COMPLETED")
    print("=" * 70)

    print(
        f"\nOriginal aligned features : {len(cross)}"
    )

    print(
        f"Initial selected features: {len(selected)}"
    )

    print("\nSelected candidates:")

    for i, feature in enumerate(
        selected,
        start=1
    ):

        print(
            f"{i:2}. {feature}"
        )

    print("\nNext step:")
    print(
        "Validate the selected features and determine "
        "the final pruning threshold."
    )


if __name__ == "__main__":
    main()