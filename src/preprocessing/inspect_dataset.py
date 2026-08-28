from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw/CICIDS2017")

files = sorted(DATA_DIR.glob("*.csv"))

print("=" * 70)
print("CIC-IDS2017 DATASET OVERVIEW")
print("=" * 70)

print(f"\nNumber of CSV files: {len(files)}")

total_rows = 0
total_missing = 0

for file in files:
    print("\n" + "-" * 70)
    print(f"FILE: {file.name}")
    print("-" * 70)

    df = pd.read_csv(file)

    rows, columns = df.shape

    total_rows += rows

    missing = df.isnull().sum().sum()
    total_missing += missing

    print(f"Rows: {rows:,}")
    print(f"Columns: {columns}")
    print(f"Missing values: {missing}")

    print("\nLabels:")
    print(df[" Label"].value_counts())

print("\n" + "=" * 70)
print("TOTAL")
print("=" * 70)

print(f"Total rows: {total_rows:,}")
print(f"Total missing values: {total_missing}")