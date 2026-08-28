from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "aligned_normalized"

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "feature_compatibility"
    / "normalized_distribution_validation"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


CIC_FILE = INPUT_DIR / "cic_normalized_X.csv"
UNSW_FILE = INPUT_DIR / "unsw_normalized_X.csv"


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_SIZE = 100_000
RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("CIC-IDS2017 + UNSW-NB15")
    print("NORMALIZED DISTRIBUTION VALIDATION")
    print("=" * 70)

    print("\nLoading CIC-IDS2017:")
    print(CIC_FILE)

    cic = pd.read_csv(CIC_FILE)

    print(f"Rows    : {len(cic):,}")
    print(f"Columns : {len(cic.columns)}")

    print("\nLoading UNSW-NB15:")
    print(UNSW_FILE)

    unsw = pd.read_csv(UNSW_FILE)

    print(f"Rows    : {len(unsw):,}")
    print(f"Columns : {len(unsw.columns)}")

    return cic, unsw


# ============================================================
# VALIDATION
# ============================================================

def validate_structure(cic, unsw):

    print("\n" + "=" * 70)
    print("STRUCTURE VALIDATION")
    print("=" * 70)

    if list(cic.columns) != list(unsw.columns):
        raise ValueError("Feature columns do not match.")

    print("✓ Feature columns match")

    if not all(pd.api.types.is_numeric_dtype(cic[c]) for c in cic.columns):
        raise ValueError("CIC contains non-numeric features.")

    if not all(pd.api.types.is_numeric_dtype(unsw[c]) for c in unsw.columns):
        raise ValueError("UNSW contains non-numeric features.")

    print("✓ CIC features are numeric")
    print("✓ UNSW features are numeric")

    cic_missing = cic.isnull().sum().sum()
    unsw_missing = unsw.isnull().sum().sum()

    print(f"CIC missing values : {cic_missing}")
    print(f"UNSW missing values: {unsw_missing}")

    if cic_missing != 0 or unsw_missing != 0:
        raise ValueError("Missing values detected.")

    print("✓ No missing values")


# ============================================================
# SAMPLE DATA
# ============================================================

def create_samples(cic, unsw):

    print("\n" + "=" * 70)
    print("CREATING REPRODUCIBLE SAMPLES")
    print("=" * 70)

    cic_sample = cic.sample(
        n=min(SAMPLE_SIZE, len(cic)),
        random_state=RANDOM_STATE
    )

    unsw_sample = unsw.sample(
        n=min(SAMPLE_SIZE, len(unsw)),
        random_state=RANDOM_STATE
    )

    print(f"CIC sample : {len(cic_sample):,}")
    print(f"UNSW sample: {len(unsw_sample):,}")

    return cic_sample, unsw_sample


# ============================================================
# STATISTICAL SUMMARY
# ============================================================

def calculate_statistics(cic, unsw):

    print("\n" + "=" * 70)
    print("NORMALIZED STATISTICAL SUMMARY")
    print("=" * 70)

    rows = []

    for feature in cic.columns:

        cic_values = cic[feature].values
        unsw_values = unsw[feature].values

        cic_mean = np.mean(cic_values)
        unsw_mean = np.mean(unsw_values)

        cic_std = np.std(cic_values)
        unsw_std = np.std(unsw_values)

        rows.append({
            "feature": feature,
            "cic_mean": cic_mean,
            "unsw_mean": unsw_mean,
            "cic_std": cic_std,
            "unsw_std": unsw_std,
            "cic_min": np.min(cic_values),
            "unsw_min": np.min(unsw_values),
            "cic_max": np.max(cic_values),
            "unsw_max": np.max(unsw_values),
            "cic_median": np.median(cic_values),
            "unsw_median": np.median(unsw_values),
            "mean_difference": abs(cic_mean - unsw_mean),
            "std_difference": abs(cic_std - unsw_std)
        })

    result = pd.DataFrame(rows)

    output = RESULT_DIR / "normalized_distribution_summary.csv"

    result.to_csv(output, index=False)

    print(result.to_string(index=False))

    print(f"\n✓ Saved:")
    print(output)

    return result


# ============================================================
# WASSERSTEIN DISTANCE
# ============================================================

def calculate_wasserstein(cic, unsw):

    print("\n" + "=" * 70)
    print("WASSERSTEIN DISTRIBUTION DISTANCE")
    print("=" * 70)

    rows = []

    for feature in cic.columns:

        cic_values = cic[feature].values
        unsw_values = unsw[feature].values

        distance = wasserstein_distance(
            cic_values,
            unsw_values
        )

        rows.append({
            "feature": feature,
            "wasserstein_distance": distance
        })

    result = pd.DataFrame(rows)

    result = result.sort_values(
        "wasserstein_distance",
        ascending=False
    )

    output = RESULT_DIR / "normalized_wasserstein_distance.csv"

    result.to_csv(output, index=False)

    print(result.to_string(index=False))

    print(f"\n✓ Saved:")
    print(output)

    return result


# ============================================================
# CORRELATION COMPARISON
# ============================================================

def calculate_correlations(cic, unsw):

    print("\n" + "=" * 70)
    print("CORRELATION COMPARISON")
    print("=" * 70)

    cic_corr = cic.corr()
    unsw_corr = unsw.corr()

    difference = (cic_corr - unsw_corr).abs()

    mean_difference = difference.values.mean()
    max_difference = difference.values.max()

    print(
        f"Mean absolute correlation difference: "
        f"{mean_difference:.6f}"
    )

    print(
        f"Maximum correlation difference: "
        f"{max_difference:.6f}"
    )

    cic_corr.to_csv(
        RESULT_DIR / "cic_normalized_correlation.csv"
    )

    unsw_corr.to_csv(
        RESULT_DIR / "unsw_normalized_correlation.csv"
    )

    difference.to_csv(
        RESULT_DIR / "normalized_correlation_difference.csv"
    )

    print("\n✓ Correlation matrices saved")

    return mean_difference, max_difference


# ============================================================
# FINAL REPORT
# ============================================================

def create_final_report(
    cic,
    unsw,
    wasserstein,
    mean_corr_diff,
    max_corr_diff
):

    mean_wasserstein = wasserstein[
        "wasserstein_distance"
    ].mean()

    median_wasserstein = wasserstein[
        "wasserstein_distance"
    ].median()

    max_wasserstein = wasserstein[
        "wasserstein_distance"
    ].max()

    report = {

        "cic_rows": int(len(cic)),
        "unsw_rows": int(len(unsw)),

        "aligned_features": int(len(cic.columns)),

        "mean_wasserstein_distance":
            float(mean_wasserstein),

        "median_wasserstein_distance":
            float(median_wasserstein),

        "maximum_wasserstein_distance":
            float(max_wasserstein),

        "mean_correlation_difference":
            float(mean_corr_diff),

        "maximum_correlation_difference":
            float(max_corr_diff),

        "normalization": "StandardScaler",
        "random_state": RANDOM_STATE,
        "sample_size": SAMPLE_SIZE
    }

    output = (
        RESULT_DIR
        / "normalized_distribution_validation_summary.json"
    )

    with open(output, "w") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 70)
    print("FINAL NORMALIZED DISTRIBUTION VALIDATION")
    print("=" * 70)

    print(f"CIC rows  : {len(cic):,}")
    print(f"UNSW rows : {len(unsw):,}")
    print(f"Features  : {len(cic.columns)}")

    print(
        f"Mean Wasserstein distance: "
        f"{mean_wasserstein:.6f}"
    )

    print(
        f"Median Wasserstein distance: "
        f"{median_wasserstein:.6f}"
    )

    print(
        f"Maximum Wasserstein distance: "
        f"{max_wasserstein:.6f}"
    )

    print(
        f"Mean correlation difference: "
        f"{mean_corr_diff:.6f}"
    )

    print(f"\n✓ Final report saved:")
    print(output)

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    cic, unsw = load_data()

    validate_structure(cic, unsw)

    cic_sample, unsw_sample = create_samples(
        cic,
        unsw
    )

    calculate_statistics(
        cic_sample,
        unsw_sample
    )

    wasserstein = calculate_wasserstein(
        cic_sample,
        unsw_sample
    )

    mean_corr_diff, max_corr_diff = calculate_correlations(
        cic_sample,
        unsw_sample
    )

    create_final_report(
        cic,
        unsw,
        wasserstein,
        mean_corr_diff,
        max_corr_diff
    )

    print("\n" + "=" * 70)
    print("NORMALIZED DISTRIBUTION VALIDATION COMPLETED")
    print("=" * 70)

    print("\nNEXT STEP:")
    print(
        "Proceed to feature importance ranking "
        "on the aligned dataset."
    )


if __name__ == "__main__":
    main()