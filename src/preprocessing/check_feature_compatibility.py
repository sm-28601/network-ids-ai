"""
CIC-IDS2017 + UNSW-NB15
Feature Compatibility Analysis
--------------------------------

Purpose:
1. Load CIC-IDS2017 feature data.
2. Load processed UNSW-NB15 feature data.
3. Compare their feature names.
4. Find common features.
5. Find CIC-only features.
6. Find UNSW-only features.
7. Check data types.
8. Save compatibility results.

IMPORTANT:
This script DOES NOT modify either dataset.
It is only an analysis step before cross-dataset feature selection.
"""

from pathlib import Path
import json
import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CIC_X_PATH = PROJECT_ROOT / "data" / "processed" / "X_train_scaled.csv"
UNSW_X_PATH = PROJECT_ROOT / "data" / "processed" / "UNSWNB15" / "unsw_X.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "feature_compatibility"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# HELPERS
# ============================================================

def normalize_feature_name(name):
    """
    Normalize a feature name only for comparison.

    We DO NOT rename the actual datasets here.
    """

    name = str(name).strip()

    # Remove accidental surrounding spaces
    name = " ".join(name.split())

    # Make comparison case-insensitive
    return name.lower()


def load_feature_file(path, name):
    """
    Load a CSV and return dataframe.
    """

    print("\n" + "-" * 70)
    print(f"LOADING {name}")
    print("-" * 70)

    print(f"Path: {path}")

    if not path.exists():
        raise FileNotFoundError(
            f"{name} file not found:\n{path}"
        )

    df = pd.read_csv(
        path,
        nrows=5,
        low_memory=False
    )

    print(f"Columns: {len(df.columns)}")

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 + UNSW-NB15")
    print("FEATURE COMPATIBILITY ANALYSIS")
    print("=" * 70)

    print("\nProject root:")
    print(PROJECT_ROOT)

    # --------------------------------------------------------
    # Load feature headers only
    # --------------------------------------------------------

    cic_df = load_feature_file(
        CIC_X_PATH,
        "CIC-IDS2017"
    )

    unsw_df = load_feature_file(
        UNSW_X_PATH,
        "UNSW-NB15"
    )

    cic_columns = list(cic_df.columns)
    unsw_columns = list(unsw_df.columns)

    # --------------------------------------------------------
    # Remove obvious label columns if present
    # --------------------------------------------------------

    label_columns = {
        "label",
        "Label",
        "binary_label",
        "Binary_Label",
        "attack_cat",
        "Attack_cat"
    }

    cic_features = [
        c for c in cic_columns
        if c not in label_columns
    ]

    unsw_features = [
        c for c in unsw_columns
        if c not in label_columns
    ]

    # --------------------------------------------------------
    # Normalized mapping
    # --------------------------------------------------------

    cic_normalized = {
        normalize_feature_name(c): c
        for c in cic_features
    }

    unsw_normalized = {
        normalize_feature_name(c): c
        for c in unsw_features
    }

    cic_set = set(cic_normalized.keys())
    unsw_set = set(unsw_normalized.keys())

    common_set = cic_set & unsw_set
    cic_only_set = cic_set - unsw_set
    unsw_only_set = unsw_set - cic_set

    common_features = [
        cic_normalized[x]
        for x in sorted(common_set)
    ]

    cic_only_features = [
        cic_normalized[x]
        for x in sorted(cic_only_set)
    ]

    unsw_only_features = [
        unsw_normalized[x]
        for x in sorted(unsw_only_set)
    ]

    # --------------------------------------------------------
    # Print summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FEATURE SUMMARY")
    print("=" * 70)

    print(f"\nCIC total features  : {len(cic_features)}")
    print(f"UNSW total features : {len(unsw_features)}")
    print(f"Common features     : {len(common_features)}")
    print(f"CIC-only features   : {len(cic_only_features)}")
    print(f"UNSW-only features  : {len(unsw_only_features)}")

    # --------------------------------------------------------
    # Compatibility percentage
    # --------------------------------------------------------

    cic_percentage = (
        len(common_features) / len(cic_features) * 100
        if cic_features else 0
    )

    unsw_percentage = (
        len(common_features) / len(unsw_features) * 100
        if unsw_features else 0
    )

    print("\nCOMPATIBILITY")
    print("-" * 70)

    print(
        f"Common / CIC features  : {cic_percentage:.2f}%"
    )

    print(
        f"Common / UNSW features : {unsw_percentage:.2f}%"
    )

    # --------------------------------------------------------
    # Common features
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("COMMON FEATURES")
    print("=" * 70)

    if common_features:

        for i, feature in enumerate(
            common_features,
            start=1
        ):
            print(f"{i:3}. {feature}")

    else:

        print("No common features found.")

    # --------------------------------------------------------
    # CIC-only
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CIC-IDS2017 ONLY FEATURES")
    print("=" * 70)

    if cic_only_features:

        for i, feature in enumerate(
            cic_only_features,
            start=1
        ):
            print(f"{i:3}. {feature}")

    else:

        print("None.")

    # --------------------------------------------------------
    # UNSW-only
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("UNSW-NB15 ONLY FEATURES")
    print("=" * 70)

    if unsw_only_features:

        for i, feature in enumerate(
            unsw_only_features,
            start=1
        ):
            print(f"{i:3}. {feature}")

    else:

        print("None.")

    # --------------------------------------------------------
    # Data type comparison
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DATA TYPE COMPATIBILITY")
    print("=" * 70)

    # Read small samples
    cic_sample = pd.read_csv(
        CIC_X_PATH,
        nrows=1000,
        low_memory=False
    )

    unsw_sample = pd.read_csv(
        UNSW_X_PATH,
        nrows=1000,
        low_memory=False
    )

    dtype_rows = []

    for feature in common_features:

        cic_column = cic_normalized[
            normalize_feature_name(feature)
        ]

        unsw_column = unsw_normalized[
            normalize_feature_name(feature)
        ]

        cic_dtype = str(
            cic_sample[cic_column].dtype
        )

        unsw_dtype = str(
            unsw_sample[unsw_column].dtype
        )

        dtype_rows.append(
            {
                "Feature": feature,
                "CIC_Feature": cic_column,
                "UNSW_Feature": unsw_column,
                "CIC_Dtype": cic_dtype,
                "UNSW_Dtype": unsw_dtype,
                "Same_Dtype": cic_dtype == unsw_dtype
            }
        )

    dtype_df = pd.DataFrame(dtype_rows)

    if not dtype_df.empty:

        same_dtype = dtype_df[
            "Same_Dtype"
        ].sum()

        different_dtype = len(dtype_df) - same_dtype

        print(
            f"\nCommon features checked : {len(dtype_df)}"
        )

        print(
            f"Same dtype              : {same_dtype}"
        )

        print(
            f"Different dtype         : {different_dtype}"
        )

        different_rows = dtype_df[
            ~dtype_df["Same_Dtype"]
        ]

        if not different_rows.empty:

            print("\nFeatures with different dtypes:")

            print(
                different_rows.to_string(
                    index=False
                )
            )

    # --------------------------------------------------------
    # Save common features
    # --------------------------------------------------------

    common_path = (
        OUTPUT_DIR /
        "common_features.csv"
    )

    pd.DataFrame(
        {
            "Feature": common_features
        }
    ).to_csv(
        common_path,
        index=False
    )

    # --------------------------------------------------------
    # Save CIC-only features
    # --------------------------------------------------------

    cic_only_path = (
        OUTPUT_DIR /
        "cic_only_features.csv"
    )

    pd.DataFrame(
        {
            "Feature": cic_only_features
        }
    ).to_csv(
        cic_only_path,
        index=False
    )

    # --------------------------------------------------------
    # Save UNSW-only features
    # --------------------------------------------------------

    unsw_only_path = (
        OUTPUT_DIR /
        "unsw_only_features.csv"
    )

    pd.DataFrame(
        {
            "Feature": unsw_only_features
        }
    ).to_csv(
        unsw_only_path,
        index=False
    )

    # --------------------------------------------------------
    # Save dtype comparison
    # --------------------------------------------------------

    dtype_path = (
        OUTPUT_DIR /
        "dtype_comparison.csv"
    )

    dtype_df.to_csv(
        dtype_path,
        index=False
    )

    # --------------------------------------------------------
    # Save JSON summary
    # --------------------------------------------------------

    summary = {
        "cic_total_features": len(cic_features),
        "unsw_total_features": len(unsw_features),
        "common_features": len(common_features),
        "cic_only_features": len(cic_only_features),
        "unsw_only_features": len(unsw_only_features),
        "cic_compatibility_percent": round(
            cic_percentage,
            2
        ),
        "unsw_compatibility_percent": round(
            unsw_percentage,
            2
        ),
        "common_feature_names": common_features
    }

    summary_path = (
        OUTPUT_DIR /
        "compatibility_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FILES SAVED")
    print("=" * 70)

    print(f"✓ {common_path}")
    print(f"✓ {cic_only_path}")
    print(f"✓ {unsw_only_path}")
    print(f"✓ {dtype_path}")
    print(f"✓ {summary_path}")

    print("\n" + "=" * 70)
    print("FEATURE COMPATIBILITY ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nNEXT STEP:")
    print(
        "Use the common-feature result to design "
        "cross-dataset feature selection."
    )


if __name__ == "__main__":
    main()