import pandas as pd
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = Path("data/processed/CICIDS2017_combined.csv")
OUTPUT_FILE = Path("data/processed/CICIDS2017_features_cleaned.csv")


# ============================================================
# CONFIGURATION
# ============================================================

LABEL_COLUMN = "Label"


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("CIC-IDS2017 FEATURE CLEANING")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully.")
print(f"Original shape: {df.shape}")


# ============================================================
# STANDARDIZE COLUMN NAMES
# ============================================================

print("\n" + "-" * 70)
print("STANDARDIZING COLUMN NAMES")
print("-" * 70)

df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_")
)

print("Column names standardized.")


# ============================================================
# SEPARATE FEATURES AND LABEL
# ============================================================

features = df.drop(columns=[LABEL_COLUMN])
labels = df[LABEL_COLUMN]

print(f"\nNumber of features: {features.shape[1]}")
print(f"Label column: {LABEL_COLUMN}")


# ============================================================
# FIND CONSTANT FEATURES
# ============================================================

print("\n" + "-" * 70)
print("CHECKING CONSTANT FEATURES")
print("-" * 70)

constant_features = []

for column in features.columns:
    if features[column].nunique(dropna=False) <= 1:
        constant_features.append(column)

print(f"Constant features found: {len(constant_features)}")

for column in constant_features:
    print(f"  - {column}")


# ============================================================
# REMOVE CONSTANT FEATURES
# ============================================================

if constant_features:
    features = features.drop(columns=constant_features)

print(f"\nFeatures after removing constants: {features.shape[1]}")


# ============================================================
# CHECK DUPLICATES
# ============================================================

print("\n" + "-" * 70)
print("CHECKING DUPLICATE ROWS")
print("-" * 70)

combined = pd.concat([features, labels], axis=1)

duplicate_count = combined.duplicated().sum()

print(f"Duplicate rows found: {duplicate_count}")

if duplicate_count > 0:
    combined = combined.drop_duplicates()

print(f"Rows after duplicate removal: {len(combined):,}")


# ============================================================
# CHECK MISSING VALUES
# ============================================================

print("\n" + "-" * 70)
print("CHECKING MISSING VALUES")
print("-" * 70)

missing_values = combined.isnull().sum().sum()

print(f"Total missing values: {missing_values}")

if missing_values == 0:
    print("✓ No missing values")


# ============================================================
# CHECK INFINITE VALUES
# ============================================================

print("\n" + "-" * 70)
print("CHECKING INFINITE VALUES")
print("-" * 70)

numeric_columns = combined.select_dtypes(include="number").columns

infinite_count = (
    combined[numeric_columns]
    .isin([float("inf"), float("-inf")])
    .sum()
    .sum()
)

print(f"Total infinite values: {infinite_count}")

if infinite_count == 0:
    print("✓ No infinite values")


# ============================================================
# CHECK NEGATIVE VALUES
# ============================================================

print("\n" + "-" * 70)
print("CHECKING NEGATIVE VALUES")
print("-" * 70)

negative_summary = {}

for column in numeric_columns:
    count = (combined[column] < 0).sum()

    if count > 0:
        negative_summary[column] = count

if negative_summary:
    print("Features containing negative values:")

    for column, count in negative_summary.items():
        print(f"  - {column}: {count:,}")

else:
    print("✓ No negative values found")


# ============================================================
# SAVE CLEANED DATASET
# ============================================================

print("\n" + "-" * 70)
print("SAVING CLEANED DATASET")
print("-" * 70)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

combined.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nSaved to:")
print(OUTPUT_FILE)

print(f"\nFinal shape: {combined.shape}")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FEATURE CLEANING COMPLETED")
print("=" * 70)

print(f"Original rows:       {len(df):,}")
print(f"Final rows:          {len(combined):,}")

print(f"Original features:   {len(df.columns) - 1}")
print(f"Final features:      {len(combined.columns) - 1}")

print(f"Constant features removed: {len(constant_features)}")
print(f"Duplicate rows removed:    {duplicate_count:,}")

print("\nOutput file:")
print(OUTPUT_FILE)

print("\n✓ Feature cleaning completed successfully.")