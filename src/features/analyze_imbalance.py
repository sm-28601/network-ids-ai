import pandas as pd
import os


# ============================================================
# CIC-IDS2017 CLASS IMBALANCE ANALYSIS
# ============================================================

print("=" * 70)
print("CIC-IDS2017 CLASS IMBALANCE ANALYSIS")
print("=" * 70)


TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"


# ------------------------------------------------------------
# CHECK FILES
# ------------------------------------------------------------

print("\nChecking datasets...")

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"Training dataset not found: {TRAIN_PATH}")

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(f"Testing dataset not found: {TEST_PATH}")

print("✓ Training dataset found")
print("✓ Testing dataset found")


# ------------------------------------------------------------
# LOAD LABELS ONLY
# ------------------------------------------------------------

print("\n" + "-" * 70)
print("LOADING LABEL INFORMATION")
print("-" * 70)

train_labels = pd.read_csv(
    TRAIN_PATH,
    usecols=["Label", "Binary_Label"]
)

test_labels = pd.read_csv(
    TEST_PATH,
    usecols=["Label", "Binary_Label"]
)

print(f"Training rows: {len(train_labels):,}")
print(f"Testing rows:  {len(test_labels):,}")


# ============================================================
# 1. BINARY CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("1. BINARY CLASS DISTRIBUTION")
print("=" * 70)


train_binary = train_labels["Binary_Label"].value_counts().sort_index()
test_binary = test_labels["Binary_Label"].value_counts().sort_index()


total_train = len(train_labels)
total_test = len(test_labels)


print("\nTRAINING SET")
print("-" * 70)

for label, count in train_binary.items():

    percentage = (count / total_train) * 100

    name = "BENIGN / NORMAL" if label == 0 else "ATTACK"

    print(
        f"{name:<20} {count:>12,} "
        f"({percentage:>6.2f}%)"
    )


print("\nTESTING SET")
print("-" * 70)

for label, count in test_binary.items():

    percentage = (count / total_test) * 100

    name = "BENIGN / NORMAL" if label == 0 else "ATTACK"

    print(
        f"{name:<20} {count:>12,} "
        f"({percentage:>6.2f}%)"
    )


# ------------------------------------------------------------
# BINARY IMBALANCE RATIO
# ------------------------------------------------------------

majority_binary = train_binary.max()
minority_binary = train_binary.min()

binary_ratio = majority_binary / minority_binary

print("\nBinary imbalance ratio:")
print(f"{binary_ratio:.2f}:1")


# ============================================================
# 2. MULTI-CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("2. MULTI-CLASS DISTRIBUTION")
print("=" * 70)


train_classes = train_labels["Label"].value_counts()
test_classes = test_labels["Label"].value_counts()


print("\nTRAINING SET")
print("-" * 70)

for label, count in train_classes.items():

    percentage = (count / total_train) * 100

    print(
        f"{str(label):<35} "
        f"{count:>10,} "
        f"({percentage:>6.3f}%)"
    )


print("\nTESTING SET")
print("-" * 70)

for label, count in test_classes.items():

    percentage = (count / total_test) * 100

    print(
        f"{str(label):<35} "
        f"{count:>10,} "
        f"({percentage:>6.3f}%)"
    )


# ============================================================
# 3. MULTI-CLASS IMBALANCE RATIO
# ============================================================

print("\n" + "=" * 70)
print("3. MULTI-CLASS IMBALANCE")
print("=" * 70)


largest_class = train_classes.idxmax()
smallest_class = train_classes.idxmin()

largest_count = train_classes.max()
smallest_count = train_classes.min()

multi_ratio = largest_count / smallest_count


print(f"Largest class:")
print(f"  {largest_class}")
print(f"  {largest_count:,} samples")


print(f"\nSmallest class:")
print(f"  {smallest_class}")
print(f"  {smallest_count:,} samples")


print(f"\nMulti-class imbalance ratio:")
print(f"  {multi_ratio:,.2f}:1")


# ============================================================
# 4. VERY RARE CLASSES
# ============================================================

print("\n" + "=" * 70)
print("4. VERY RARE CLASSES")
print("=" * 70)


rare_threshold = 1000

rare_classes = train_classes[
    train_classes < rare_threshold
].sort_values()


if len(rare_classes) == 0:

    print("No classes below the rare-class threshold.")

else:

    print(
        f"Classes with fewer than "
        f"{rare_threshold:,} training samples:"
    )

    print()

    for label, count in rare_classes.items():

        percentage = (count / total_train) * 100

        print(
            f"{str(label):<35} "
            f"{count:>8,} "
            f"({percentage:>6.3f}%)"
        )


# ============================================================
# 5. TRAIN / TEST CLASS CONSISTENCY
# ============================================================

print("\n" + "=" * 70)
print("5. TRAIN / TEST CLASS CONSISTENCY")
print("=" * 70)


train_class_set = set(train_classes.index)
test_class_set = set(test_classes.index)


missing_from_test = train_class_set - test_class_set
missing_from_train = test_class_set - train_class_set


if not missing_from_test and not missing_from_train:

    print("✓ All classes are present in both train and test sets.")

else:

    if missing_from_test:
        print("Classes missing from test set:")
        for label in missing_from_test:
            print(f"  - {label}")

    if missing_from_train:
        print("Classes missing from training set:")
        for label in missing_from_train:
            print(f"  - {label}")


# ============================================================
# 6. BINARY VS MULTI-CLASS PROBLEM
# ============================================================

print("\n" + "=" * 70)
print("6. PROBLEM STRUCTURE")
print("=" * 70)


print(f"Total attack types: {len(train_classes) - 1}")
print(f"Total classes including BENIGN: {len(train_classes)}")


print("\nBinary classification:")
print("  0 = BENIGN")
print("  1 = ATTACK")


print("\nMulti-class classification:")
print("  BENIGN + individual attack categories")


# ============================================================
# 7. RECOMMENDATION
# ============================================================

print("\n" + "=" * 70)
print("7. IMBALANCE HANDLING RECOMMENDATION")
print("=" * 70)


print("""
Based on the dataset distribution:

1. Binary classification:
   - Use class weighting rather than aggressive oversampling.
   - This keeps the large dataset manageable.

2. Multi-class classification:
   - Use class-weighted learning.
   - Evaluate using macro F1-score and per-class recall.
   - Do NOT blindly oversample extremely rare classes.

3. Very rare attacks:
   - Classes with extremely few samples require special attention.
   - Their metrics may be unstable.
   - We should report per-class performance instead of relying
     only on overall accuracy.

4. Test set:
   - NEVER apply SMOTE or oversampling to the test set.
   - Keep the test distribution unchanged.

5. Training set:
   - Any balancing operation will be applied ONLY to training data.
""")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("IMBALANCE ANALYSIS COMPLETED")
print("=" * 70)

print(f"\nTraining samples: {len(train_labels):,}")
print(f"Testing samples:  {len(test_labels):,}")

print(f"Number of classes: {len(train_classes)}")

print(
    f"Binary imbalance ratio: "
    f"{binary_ratio:.2f}:1"
)

print(
    f"Multi-class imbalance ratio: "
    f"{multi_ratio:,.2f}:1"
)

print(f"Rare classes (< {rare_threshold} samples): {len(rare_classes)}")

print("\n✓ No datasets were modified.")
print("✓ Imbalance analysis completed successfully.")