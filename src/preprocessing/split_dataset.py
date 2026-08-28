import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

INPUT_FILE = Path(
    "data/processed/CICIDS2017_labeled.csv"
)

TRAIN_FILE = Path(
    "data/processed/train.csv"
)

TEST_FILE = Path(
    "data/processed/test.csv"
)


# ============================================================
# CONFIGURATION
# ============================================================

LABEL_COLUMN = "Label"
BINARY_LABEL_COLUMN = "Binary_Label"

TEST_SIZE = 0.20
RANDOM_STATE = 42


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("CIC-IDS2017 TRAIN / TEST SPLIT")
print("=" * 70)

print("\nLoading labeled dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully.")
print(f"Dataset shape: {df.shape}")


# ============================================================
# CHECK LABELS
# ============================================================

print("\n" + "-" * 70)
print("LABEL INFORMATION")
print("-" * 70)

print(f"Original label column: {LABEL_COLUMN}")
print(f"Binary label column:   {BINARY_LABEL_COLUMN}")

print("\nClass distribution before split:")

print(
    df[LABEL_COLUMN]
    .value_counts()
    .to_string()
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

print("\n" + "-" * 70)
print("CREATING TRAIN / TEST SETS")
print("-" * 70)

print(f"Test size: {TEST_SIZE * 100:.0f}%")
print(f"Train size: {(1 - TEST_SIZE) * 100:.0f}%")
print(f"Random state: {RANDOM_STATE}")

train_df, test_df = train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df[LABEL_COLUMN]
)


# ============================================================
# RESET INDEX
# ============================================================

train_df = train_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)


# ============================================================
# DISPLAY SIZES
# ============================================================

print("\n" + "-" * 70)
print("SPLIT RESULTS")
print("-" * 70)

print(f"Total rows: {len(df):,}")
print(f"Training rows: {len(train_df):,}")
print(f"Testing rows: {len(test_df):,}")


# ============================================================
# VERIFY CLASS DISTRIBUTION
# ============================================================

print("\n" + "-" * 70)
print("TRAINING CLASS DISTRIBUTION")
print("-" * 70)

print(
    train_df[LABEL_COLUMN]
    .value_counts()
    .to_string()
)


print("\n" + "-" * 70)
print("TESTING CLASS DISTRIBUTION")
print("-" * 70)

print(
    test_df[LABEL_COLUMN]
    .value_counts()
    .to_string()
)


# ============================================================
# VERIFY BINARY DISTRIBUTION
# ============================================================

print("\n" + "-" * 70)
print("BINARY LABEL DISTRIBUTION")
print("-" * 70)

print("\nTraining:")

print(
    train_df[BINARY_LABEL_COLUMN]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nTesting:")

print(
    test_df[BINARY_LABEL_COLUMN]
    .value_counts()
    .sort_index()
    .to_string()
)


# ============================================================
# SAVE DATASETS
# ============================================================

print("\n" + "-" * 70)
print("SAVING TRAIN / TEST DATASETS")
print("-" * 70)

TRAIN_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

train_df.to_csv(
    TRAIN_FILE,
    index=False
)

test_df.to_csv(
    TEST_FILE,
    index=False
)

print(f"\nTraining dataset saved to:")
print(TRAIN_FILE)

print(f"\nTesting dataset saved to:")
print(TEST_FILE)


# ============================================================
# VERIFY NO OVERLAP
# ============================================================

print("\n" + "-" * 70)
print("CHECKING TRAIN / TEST OVERLAP")
print("-" * 70)

# Use all columns to check whether identical rows exist
train_hashes = pd.util.hash_pandas_object(
    train_df,
    index=False
)

test_hashes = pd.util.hash_pandas_object(
    test_df,
    index=False
)

overlap = len(
    set(train_hashes).intersection(set(test_hashes))
)

print(f"Identical rows appearing in both sets: {overlap}")

if overlap == 0:
    print("✓ No train/test overlap detected")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("TRAIN / TEST SPLIT COMPLETED")
print("=" * 70)

print(f"Total rows:       {len(df):,}")
print(f"Training rows:    {len(train_df):,}")
print(f"Testing rows:     {len(test_df):,}")

print("\nFiles created:")

print(f"  ✓ {TRAIN_FILE}")
print(f"  ✓ {TEST_FILE}")

print("\n✓ Dataset split completed successfully.")