"""
CIC-IDS2017 Label Cleanup Utility

Fixes corrupted attack-label characters for display and reporting.

IMPORTANT:
This does NOT change the trained model or retrain anything.
It only cleans label strings when they are displayed, evaluated,
saved, or plotted.
"""

# Corrupted labels currently appearing in the project
LABEL_MAP = {
    "Web Attack � Brute Force": "Web Attack - Brute Force",
    "Web Attack � Sql Injection": "Web Attack - Sql Injection",
    "Web Attack � XSS": "Web Attack - XSS",
}


def clean_label(label):
    """
    Clean a single label.
    """
    if label is None:
        return label

    label = str(label)

    return LABEL_MAP.get(label, label)


def clean_labels(labels):
    """
    Clean a list, NumPy array, or pandas Series of labels.
    """
    try:
        return labels.map(clean_label)
    except AttributeError:
        return [clean_label(label) for label in labels]


def clean_label_list(labels):
    """
    Clean a list of labels and return a normal Python list.
    """
    return [clean_label(label) for label in labels]


def clean_dataframe_labels(df, columns=None):
    """
    Clean label columns inside a pandas DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe.

    columns : list, optional
        Columns containing labels.
        Default: Label and Binary_Label if present.
    """

    if columns is None:
        columns = []

        if "Label" in df.columns:
            columns.append("Label")

        if "Binary_Label" in df.columns:
            columns.append("Binary_Label")

    for column in columns:
        if column in df.columns:
            df[column] = df[column].apply(clean_label)

    return df


if __name__ == "__main__":
    print("=" * 70)
    print("CIC-IDS2017 LABEL CLEANUP TEST")
    print("=" * 70)

    test_labels = [
        "BENIGN",
        "Bot",
        "DDoS",
        "DoS Hulk",
        "Web Attack � Brute Force",
        "Web Attack � Sql Injection",
        "Web Attack � XSS",
        "PortScan",
    ]

    print("\nBEFORE CLEANUP:")
    for label in test_labels:
        print(f"  {label}")

    cleaned = clean_label_list(test_labels)

    print("\nAFTER CLEANUP:")
    for label in cleaned:
        print(f"  {label}")

    print("\n" + "-" * 70)

    corrupted_before = sum("�" in label for label in test_labels)
    corrupted_after = sum("�" in label for label in cleaned)

    print(f"Corrupted labels before: {corrupted_before}")
    print(f"Corrupted labels after : {corrupted_after}")

    if corrupted_after == 0:
        print("\n✓ LABEL CLEANUP TEST PASSED")
    else:
        print("\n✗ LABEL CLEANUP TEST FAILED")

    print("=" * 70)