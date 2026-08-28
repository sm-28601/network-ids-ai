import pandas as pd
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = Path(
    "data/processed/CICIDS2017_features_cleaned.csv"
)

OUTPUT_FILE = Path(
    "data/processed/CICIDS2017_labeled.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "Binary_Label"


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("CIC-IDS2017 LABEL PREPARATION")
print("=" * 70)

print("\nLoading cleaned dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully.")
print(f"Dataset shape: {df.shape}")


# ============================================================
# ORIGINAL LABEL DISTRIBUTION
# ============================================================

print("\n" + "-" * 70)
print("ORIGINAL LABEL DISTRIBUTION")
print("-" * 70)

label_counts = df[LABEL_COLUMN].value_counts()

print(label_counts.to_string())


# ============================================================
# NUMBER OF CLASSES
# ============================================================

print("\n" + "-" * 70)
print("CLASS INFORMATION")
print("-" * 70)

unique_classes = df[LABEL_COLUMN].nunique()

print(f"Number of classes: {unique_classes}")

print("\nClasses:")

for class_name in sorted(df[LABEL_COLUMN].unique()):
    print(f"  - {class_name}")


# ============================================================
# CREATE BINARY LABEL
# ============================================================

print("\n" + "-" * 70)
print("CREATING BINARY LABEL")
print("-" * 70)

print("\nMapping:")
print("  BENIGN  -> 0")
print("  ATTACK  -> 1")


df[BINARY_LABEL_COLUMN] = (
    df[LABEL_COLUMN]
    .apply(lambda x: 0 if x == "BENIGN" else 1)
)


# ============================================================
# VERIFY BINARY LABEL
# ============================================================

print("\n" + "-" * 70)
print("BINARY LABEL DISTRIBUTION")
print("-" * 70)

binary_counts = df[BINARY_LABEL_COLUMN].value_counts().sort_index()

print(binary_counts)


# ============================================================
# BINARY LABEL PERCENTAGES
# ============================================================

print("\n" + "-" * 70)
print("BINARY LABEL PERCENTAGES")
print("-" * 70)

binary_percentages = (
    df[BINARY_LABEL_COLUMN]
    .value_counts(normalize=True)
    .sort_index()
    * 100
)

print(f"Normal (0): {binary_percentages.get(0, 0):.2f}%")
print(f"Attack (1): {binary_percentages.get(1, 0):.2f}%")


# ============================================================
# VERIFY LABEL CONSISTENCY
# ============================================================

print("\n" + "-" * 70)
print("VERIFYING LABEL CONSISTENCY")
print("-" * 70)

invalid_labels = df[
    ((df[LABEL_COLUMN] == "BENIGN") &
     (df[BINARY_LABEL_COLUMN] != 0))
    |
    ((df[LABEL_COLUMN] != "BENIGN") &
     (df[BINARY_LABEL_COLUMN] != 1))
]

print(f"Inconsistent labels: {len(invalid_labels)}")

if len(invalid_labels) == 0:
    print("✓ Label mapping is correct")


# ============================================================
# SAVE DATASET
# ============================================================

print("\n" + "-" * 70)
print("SAVING LABELED DATASET")
print("-" * 70)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(f"\nSaved to:")
print(OUTPUT_FILE)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("LABEL PREPARATION COMPLETED")
print("=" * 70)

print(f"Rows:              {len(df):,}")
print(f"Original classes:  {unique_classes}")
print(f"Features:          {len(df.columns) - 2}")
print(f"Original label:    {LABEL_COLUMN}")
print(f"Binary label:      {BINARY_LABEL_COLUMN}")

print("\nOutput:")
print(OUTPUT_FILE)

print("\n✓ Label preparation completed successfully.")