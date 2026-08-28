"""
CIC-IDS2017 Feature Importance Visualization

Generates feature-importance plots for:
1. Binary Random Forest
2. Multi-class Random Forest

Input:
    data/processed/X_train_scaled.csv
    models/binary_random_forest.pkl
    models/multiclass_random_forest.pkl

Output:
    results/feature_importance_binary.png
    results/feature_importance_multiclass.png
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

X_TRAIN_PATH = "data/processed/X_train_scaled.csv"

BINARY_MODEL_PATH = "models/binary_random_forest.pkl"
MULTICLASS_MODEL_PATH = "models/multiclass_random_forest.pkl"

RESULTS_DIR = "results"

BINARY_OUTPUT = os.path.join(
    RESULTS_DIR,
    "feature_importance_binary.png"
)

MULTICLASS_OUTPUT = os.path.join(
    RESULTS_DIR,
    "feature_importance_multiclass.png"
)

TOP_N = 20


# ============================================================
# FEATURE IMPORTANCE PLOT FUNCTION
# ============================================================

def create_feature_importance_plot(
    model,
    feature_names,
    title,
    output_path,
    top_n=20
):
    """
    Create and save a feature importance plot.
    """

    importances = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    top_features = importance_df.head(top_n)

    # Reverse order so most important appears at top
    top_features = top_features.iloc[::-1]

    plt.figure(figsize=(12, 9))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.title(title)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    return importance_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 FEATURE IMPORTANCE VISUALIZATION")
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
        X_TRAIN_PATH,
        BINARY_MODEL_PATH,
        MULTICLASS_MODEL_PATH
    ]

    for file_path in required_files:

        if not os.path.exists(file_path):
            print(f"✗ Missing: {file_path}")
            return

        print(f"✓ Found: {file_path}")

    # --------------------------------------------------------
    # LOAD FEATURE NAMES
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("LOADING FEATURE INFORMATION")
    print("-" * 70)

    print("Reading feature names...")

    # Only read header to avoid loading the complete
    # 2-million-row training dataset into memory.
    X_train_header = pd.read_csv(
        X_TRAIN_PATH,
        nrows=0
    )

    feature_names = list(X_train_header.columns)

    print(f"Number of features: {len(feature_names)}")

    # --------------------------------------------------------
    # LOAD BINARY MODEL
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("1. BINARY RANDOM FOREST")
    print("=" * 70)

    print("\nLoading binary model...")

    binary_model = joblib.load(
        BINARY_MODEL_PATH
    )

    print("✓ Binary model loaded")

    print("\nCalculating feature importance...")

    binary_importance = create_feature_importance_plot(
        binary_model,
        feature_names,
        "CIC-IDS2017 Binary Random Forest - Top 20 Feature Importance",
        BINARY_OUTPUT,
        TOP_N
    )

    print("\nTop 20 Binary Classification Features:")
    print("-" * 60)

    for index, row in binary_importance.head(TOP_N).iterrows():

        print(
            f"{row['Feature']:<40} "
            f"{row['Importance']:.6f}"
        )

    print(
        f"\n✓ Saved to: {BINARY_OUTPUT}"
    )

    # --------------------------------------------------------
    # LOAD MULTI-CLASS MODEL
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("2. MULTI-CLASS RANDOM FOREST")
    print("=" * 70)

    print("\nLoading multi-class model...")

    multiclass_model = joblib.load(
        MULTICLASS_MODEL_PATH
    )

    print("✓ Multi-class model loaded")

    print("\nCalculating feature importance...")

    multiclass_importance = create_feature_importance_plot(
        multiclass_model,
        feature_names,
        "CIC-IDS2017 Multi-Class Random Forest - Top 20 Feature Importance",
        MULTICLASS_OUTPUT,
        TOP_N
    )

    print("\nTop 20 Multi-Class Classification Features:")
    print("-" * 60)

    for index, row in multiclass_importance.head(TOP_N).iterrows():

        print(
            f"{row['Feature']:<40} "
            f"{row['Importance']:.6f}"
        )

    print(
        f"\n✓ Saved to: {MULTICLASS_OUTPUT}"
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE VISUALIZATION COMPLETED")
    print("=" * 70)

    print("\nCreated files:")

    print(
        f"  ✓ {BINARY_OUTPUT}"
    )

    print(
        f"  ✓ {MULTICLASS_OUTPUT}"
    )

    print("\nTop features help explain:")
    print("  - Which network-flow characteristics")
    print("    influence attack detection")
    print("  - Which features are important for")
    print("    distinguishing different attack types")
    print("  - How the Random Forest makes predictions")

    print("\n✓ Visualization completed successfully.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()