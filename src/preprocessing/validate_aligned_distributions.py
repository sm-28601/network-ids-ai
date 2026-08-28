"""
CIC-IDS2017 + UNSW-NB15
ALIGNED FEATURE DISTRIBUTION VALIDATION

Step:
Validate the statistical distribution of the 14 aligned
features between CIC-IDS2017 and UNSW-NB15.

Outputs:
- Statistical summary
- Mean/std comparison
- Quantile comparison
- Distribution similarity using Wasserstein distance
- Correlation comparison
- JSON/CSV reports
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from scipy.stats import wasserstein_distance


# ============================================================
# PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ALIGNED_DIR = PROJECT_ROOT / "data" / "processed" / "aligned"

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "feature_compatibility"
    / "distribution_validation"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


CIC_X_PATH = ALIGNED_DIR / "cic_aligned_X.csv"
UNSW_X_PATH = ALIGNED_DIR / "unsw_aligned_X.csv"


# ============================================================
# SETTINGS
# ============================================================

# Number of rows used for distribution comparison.
# Full datasets are very large, so we use a reproducible sample.
SAMPLE_SIZE = 100_000

RANDOM_STATE = 42


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def load_dataset(path, name):

    print(f"\nLoading {name}:")
    print(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}"
        )

    df = pd.read_csv(path)

    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")

    return df


def sample_dataframe(df, sample_size, random_state):

    if len(df) <= sample_size:
        return df.copy()

    return df.sample(
        n=sample_size,
        random_state=random_state
    )


def safe_numeric(series):

    return pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )


# ============================================================
# BASIC VALIDATION
# ============================================================

def validate_basic_structure(cic, unsw):

    print_header("BASIC STRUCTURE VALIDATION")

    if list(cic.columns) != list(unsw.columns):

        print("ERROR: Feature columns do not match.")

        print("\nCIC columns:")
        print(list(cic.columns))

        print("\nUNSW columns:")
        print(list(unsw.columns))

        raise ValueError(
            "CIC and UNSW aligned feature columns do not match."
        )

    print("✓ CIC and UNSW feature columns match")

    if len(cic.columns) == 0:
        raise ValueError("No aligned features found.")

    print(f"✓ Number of aligned features: {len(cic.columns)}")

    cic_missing = int(cic.isna().sum().sum())
    unsw_missing = int(unsw.isna().sum().sum())

    print(f"✓ CIC missing values : {cic_missing:,}")
    print(f"✓ UNSW missing values: {unsw_missing:,}")

    if cic_missing != 0 or unsw_missing != 0:

        raise ValueError(
            "Missing values detected in aligned datasets."
        )

    # Numeric validation

    cic_non_numeric = []
    unsw_non_numeric = []

    for column in cic.columns:

        if not pd.api.types.is_numeric_dtype(cic[column]):
            cic_non_numeric.append(column)

        if not pd.api.types.is_numeric_dtype(unsw[column]):
            unsw_non_numeric.append(column)

    if cic_non_numeric:
        print("\nNon-numeric CIC features:")
        print(cic_non_numeric)
        raise ValueError(
            "CIC contains non-numeric aligned features."
        )

    if unsw_non_numeric:
        print("\nNon-numeric UNSW features:")
        print(unsw_non_numeric)
        raise ValueError(
            "UNSW contains non-numeric aligned features."
        )

    print("✓ CIC aligned features are numeric")
    print("✓ UNSW aligned features are numeric")


# ============================================================
# STATISTICAL SUMMARY
# ============================================================

def create_statistical_summary(cic, unsw):

    print_header("STATISTICAL SUMMARY")

    records = []

    for feature in cic.columns:

        cic_values = safe_numeric(cic[feature])
        unsw_values = safe_numeric(unsw[feature])

        record = {

            "feature": feature,

            "cic_mean":
                float(cic_values.mean()),

            "unsw_mean":
                float(unsw_values.mean()),

            "cic_std":
                float(cic_values.std()),

            "unsw_std":
                float(unsw_values.std()),

            "cic_min":
                float(cic_values.min()),

            "unsw_min":
                float(unsw_values.min()),

            "cic_max":
                float(cic_values.max()),

            "unsw_max":
                float(unsw_values.max()),

            "cic_median":
                float(cic_values.median()),

            "unsw_median":
                float(unsw_values.median()),
        }

        records.append(record)

    summary = pd.DataFrame(records)

    summary["mean_ratio"] = (
        summary["cic_mean"].abs()
        /
        (summary["unsw_mean"].abs() + 1e-12)
    )

    summary["std_ratio"] = (
        summary["cic_std"].abs()
        /
        (summary["unsw_std"].abs() + 1e-12)
    )

    print(summary.to_string(index=False))

    output = RESULT_DIR / "distribution_summary.csv"

    summary.to_csv(
        output,
        index=False
    )

    print(f"\n✓ Saved:")
    print(output)

    return summary


# ============================================================
# QUANTILE COMPARISON
# ============================================================

def create_quantile_comparison(cic, unsw):

    print_header("QUANTILE COMPARISON")

    quantiles = [
        0.00,
        0.01,
        0.05,
        0.25,
        0.50,
        0.75,
        0.95,
        0.99,
        1.00
    ]

    records = []

    for feature in cic.columns:

        cic_values = safe_numeric(
            cic[feature]
        ).dropna()

        unsw_values = safe_numeric(
            unsw[feature]
        ).dropna()

        cic_q = cic_values.quantile(
            quantiles
        )

        unsw_q = unsw_values.quantile(
            quantiles
        )

        for q in quantiles:

            records.append({

                "feature": feature,

                "quantile": q,

                "cic_value":
                    float(cic_q.loc[q]),

                "unsw_value":
                    float(unsw_q.loc[q]),

                "absolute_difference":
                    float(
                        abs(
                            cic_q.loc[q]
                            -
                            unsw_q.loc[q]
                        )
                    )
            })

    result = pd.DataFrame(records)

    output = RESULT_DIR / "quantile_comparison.csv"

    result.to_csv(
        output,
        index=False
    )

    print(f"✓ Saved:")
    print(output)

    return result


# ============================================================
# WASSERSTEIN DISTANCE
# ============================================================

def calculate_wasserstein(cic, unsw):

    print_header("WASSERSTEIN DISTRIBUTION DISTANCE")

    records = []

    for feature in cic.columns:

        cic_values = safe_numeric(
            cic[feature]
        ).dropna()

        unsw_values = safe_numeric(
            unsw[feature]
        ).dropna()

        # Remove extreme infinities if present
        cic_values = cic_values[
            np.isfinite(cic_values)
        ]

        unsw_values = unsw_values[
            np.isfinite(unsw_values)
        ]

        if len(cic_values) == 0 or len(unsw_values) == 0:

            distance = np.nan

        else:

            distance = wasserstein_distance(
                cic_values,
                unsw_values
            )

        records.append({

            "feature": feature,

            "wasserstein_distance":
                float(distance)
                if not np.isnan(distance)
                else None,

            "cic_mean":
                float(cic_values.mean()),

            "unsw_mean":
                float(unsw_values.mean())
        })

    result = pd.DataFrame(records)

    result["normalized_distance"] = (
        result["wasserstein_distance"]
        /
        (
            result["cic_mean"].abs()
            +
            result["unsw_mean"].abs()
            +
            1e-12
        )
    )

    result = result.sort_values(
        "wasserstein_distance",
        ascending=False
    )

    print(
        result.to_string(index=False)
    )

    output = RESULT_DIR / "wasserstein_distance.csv"

    result.to_csv(
        output,
        index=False
    )

    print(f"\n✓ Saved:")
    print(output)

    return result


# ============================================================
# CORRELATION COMPARISON
# ============================================================

def compare_correlations(cic_sample, unsw_sample):

    print_header("CORRELATION COMPARISON")

    cic_corr = cic_sample.corr(
        numeric_only=True
    )

    unsw_corr = unsw_sample.corr(
        numeric_only=True
    )

    difference = (
        cic_corr
        -
        unsw_corr
    ).abs()

    mean_difference = float(
        difference.values.mean()
    )

    max_difference = float(
        difference.values.max()
    )

    print(
        f"Mean absolute correlation difference: "
        f"{mean_difference:.6f}"
    )

    print(
        f"Maximum correlation difference: "
        f"{max_difference:.6f}"
    )

    cic_corr.to_csv(
        RESULT_DIR / "cic_correlation.csv"
    )

    unsw_corr.to_csv(
        RESULT_DIR / "unsw_correlation.csv"
    )

    difference.to_csv(
        RESULT_DIR / "correlation_difference.csv"
    )

    print("\n✓ Correlation matrices saved")

    return {
        "mean_absolute_difference":
            mean_difference,

        "maximum_difference":
            max_difference
    }


# ============================================================
# FINAL REPORT
# ============================================================

def create_final_report(
    cic,
    unsw,
    wasserstein,
    correlation_info
):

    print_header("FINAL DISTRIBUTION VALIDATION")

    distances = wasserstein[
        "wasserstein_distance"
    ].dropna()

    if len(distances) > 0:

        mean_distance = float(
            distances.mean()
        )

        median_distance = float(
            distances.median()
        )

        max_distance = float(
            distances.max()
        )

    else:

        mean_distance = None
        median_distance = None
        max_distance = None

    report = {

        "dataset": {
            "cic_rows": int(len(cic)),
            "unsw_rows": int(len(unsw)),
            "aligned_features": int(len(cic.columns))
        },

        "sampling": {
            "sample_size": SAMPLE_SIZE,
            "random_state": RANDOM_STATE
        },

        "distribution_metrics": {

            "mean_wasserstein_distance":
                mean_distance,

            "median_wasserstein_distance":
                median_distance,

            "maximum_wasserstein_distance":
                max_distance
        },

        "correlation_metrics":
            correlation_info,

        "features":
            list(cic.columns)
    }

    output = RESULT_DIR / "distribution_validation_summary.json"

    with open(
        output,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4
        )

    print(f"✓ Final report saved:")
    print(output)

    print("\n" + "-" * 70)

    print(
        f"CIC rows  : {len(cic):,}"
    )

    print(
        f"UNSW rows : {len(unsw):,}"
    )

    print(
        f"Features  : {len(cic.columns)}"
    )

    print(
        f"Mean Wasserstein distance: "
        f"{mean_distance:.6f}"
        if mean_distance is not None
        else "Mean Wasserstein distance: N/A"
    )

    print(
        f"Median Wasserstein distance: "
        f"{median_distance:.6f}"
        if median_distance is not None
        else "Median Wasserstein distance: N/A"
    )

    print(
        f"Maximum Wasserstein distance: "
        f"{max_distance:.6f}"
        if max_distance is not None
        else "Maximum Wasserstein distance: N/A"
    )

    print(
        f"Mean correlation difference: "
        f"{correlation_info['mean_absolute_difference']:.6f}"
    )

    print("-" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 + UNSW-NB15")
    print("ALIGNED FEATURE DISTRIBUTION VALIDATION")
    print("=" * 70)

    print(f"\nProject root:")
    print(PROJECT_ROOT)

    print(f"\nAligned directory:")
    print(ALIGNED_DIR)

    print(f"\nResults directory:")
    print(RESULT_DIR)

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    print_header("LOADING ALIGNED DATASETS")

    cic = load_dataset(
        CIC_X_PATH,
        "CIC-IDS2017"
    )

    unsw = load_dataset(
        UNSW_X_PATH,
        "UNSW-NB15"
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_basic_structure(
        cic,
        unsw
    )

    # --------------------------------------------------------
    # Sample
    # --------------------------------------------------------

    print_header("CREATING REPRODUCIBLE SAMPLES")

    cic_sample = sample_dataframe(
        cic,
        SAMPLE_SIZE,
        RANDOM_STATE
    )

    unsw_sample = sample_dataframe(
        unsw,
        SAMPLE_SIZE,
        RANDOM_STATE
    )

    print(
        f"CIC sample  : {len(cic_sample):,}"
    )

    print(
        f"UNSW sample : {len(unsw_sample):,}"
    )

    # --------------------------------------------------------
    # Statistical summary
    # --------------------------------------------------------

    create_statistical_summary(
        cic_sample,
        unsw_sample
    )

    # --------------------------------------------------------
    # Quantiles
    # --------------------------------------------------------

    create_quantile_comparison(
        cic_sample,
        unsw_sample
    )

    # --------------------------------------------------------
    # Wasserstein distance
    # --------------------------------------------------------

    wasserstein = calculate_wasserstein(
        cic_sample,
        unsw_sample
    )

    # --------------------------------------------------------
    # Correlation
    # --------------------------------------------------------

    correlation_info = compare_correlations(
        cic_sample,
        unsw_sample
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    create_final_report(
        cic,
        unsw,
        wasserstein,
        correlation_info
    )

    # --------------------------------------------------------
    # Finished
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DISTRIBUTION VALIDATION COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")

    for file in sorted(RESULT_DIR.iterdir()):

        if file.is_file():

            print(f"✓ {file.name}")

    print("\nNEXT STEP:")
    print(
        "Use the distribution results to determine "
        "whether normalization/alignment is required "
        "before cross-dataset transfer learning."
    )


if __name__ == "__main__":
    main()