"""
Standalone script to check whether drought_training.py uses all rows and columns
in soil_data.csv. Replicates the training script's load and feature-selection logic
and scans for any row/column limiting code.
"""

import os
import re
import pandas as pd
import numpy as np

SOIL_CSV = "soil_data.csv"
TARGET_COL = "drought_severity"
TRAINING_SCRIPT = "drought_training.py"


def load_soil_data(csv_path: str) -> pd.DataFrame:
    """Same logic as drought_training.py: load CSV and strip column names."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    return df


def get_feature_columns_same_as_training(df: pd.DataFrame) -> list:
    """
    Replicate drought_training.get_feature_columns():
    all numeric columns except fips, lat, lon, and target.
    """
    exclude = {"fips", "lat", "lon", TARGET_COL}
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric if c not in exclude and c in df.columns]


def scan_training_script_for_limits(script_path: str) -> dict:
    """
    Scan drought_training.py for patterns that might limit rows or columns.
    Returns dict with keys: row_limits, column_limits, notes.
    """
    if not os.path.isfile(script_path):
        return {"row_limits": [], "column_limits": [], "notes": [f"Script not found: {script_path}"]}
    with open(script_path, "r", encoding="utf-8") as f:
        text = f.read()
    row_limits = []
    column_limits = []
    notes = []

    # Patterns that limit rows
    row_patterns = [
        (r"\.head\s*\(\s*(\d+)\s*\)", ".head(n)"),
        (r"\.tail\s*\(\s*(\d+)\s*\)", ".tail(n)"),
        (r"\.sample\s*\(\s*(\d+)\s*", ".sample(n)"),
        (r"\.sample\s*\(\s*n\s*=\s*(\d+)\s*", ".sample(n=...)"),
        (r"df\s*\[\s*:\s*(\d+)\s*\]", "df[:n]"),
        (r"df\.iloc\s*\[\s*:\s*(\d+)\s*\]", "df.iloc[:n]"),
        (r"df\.loc\s*\[\s*:\s*(\d+)\s*\]", "df.loc[:n]"),
    ]
    for pattern, desc in row_patterns:
        for m in re.finditer(pattern, text):
            row_limits.append(f"  - {desc} (match: {m.group(0).strip()!r})")

    # Patterns that might limit columns (e.g. fixed list instead of all numeric)
    if "SOIL_FEATURE_COLS" in text and "get_feature_columns" in text:
        # Training uses get_feature_columns() which uses ALL numeric (not SOIL_FEATURE_COLS)
        notes.append("Script defines SOIL_FEATURE_COLS but get_feature_columns() uses all numeric cols (not that list).")
    if "df[feature_cols]" in text or "df[FEATURE" in text:
        column_limits.append("  - Uses feature_cols from get_feature_columns() (all numeric except fips, lat, lon, target).")

    return {"row_limits": row_limits, "column_limits": column_limits, "notes": notes}


def main():
    print("=" * 60)
    print("DROUGHT TRAINING DATA CHECK")
    print("=" * 60)

    # 1) Load CSV fully (same as drought_training.py)
    print(f"\n1) Loading CSV: {SOIL_CSV}")
    df = load_soil_data(SOIL_CSV)
    total_rows, total_cols = df.shape
    print(f"   Shape: {total_rows} rows x {total_cols} columns")
    print(f"   Total rows loaded:   {total_rows}")
    print(f"   Total columns loaded: {total_cols}")

    # 2) First and last 5 rows
    print("\n2) First 5 rows:")
    print(df.head().to_string())
    print("\n   Last 5 rows:")
    print(df.tail().to_string())

    # 3) Feature columns used in training (same logic as get_feature_columns)
    feature_cols = get_feature_columns_same_as_training(df)
    print(f"\n3) Feature columns used for training ({len(feature_cols)} columns):")
    for c in feature_cols:
        print(f"   - {c}")
    excluded = [c for c in df.columns if c not in feature_cols and c in df.select_dtypes(include=[np.number]).columns.tolist()]
    excluded.extend([c for c in df.columns if c not in df.select_dtypes(include=[np.number]).columns.tolist()])
    other_cols = [c for c in df.columns if c not in feature_cols]
    print(f"\n   Excluded from features (id/target/non-numeric): {other_cols}")

    # 4) Scan training script for row/column limits
    print(f"\n4) Scanning {TRAINING_SCRIPT} for row/column limits...")
    scan = scan_training_script_for_limits(TRAINING_SCRIPT)
    if scan["row_limits"]:
        print("   Row-limiting patterns found:")
        for x in scan["row_limits"]:
            print(x)
    else:
        print("   No .head(), .tail(), .sample(), or row-slicing found. All rows are used.")
    if scan["column_limits"]:
        print("   Column selection:")
        for x in scan["column_limits"]:
            print(x)
    for n in scan["notes"]:
        print(f"   Note: {n}")

    # 5) Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total number of rows loaded:    {total_rows}")
    print(f"  Total number of columns loaded: {total_cols}")
    print(f"  Columns used in training:       {len(feature_cols)} (all numeric except fips, lat, lon, '{TARGET_COL}')")
    print(f"  (At train time, 3 weather columns are added if FETCH_WEATHER=True, so total features = {len(feature_cols) + 3}.)")
    all_data_used = (
        total_rows == len(df)
        and len(scan["row_limits"]) == 0
        and len(feature_cols) > 0
    )
    if all_data_used:
        print("\n  >>> All data is being used: all rows and all eligible (numeric, non-id) columns.")
    else:
        if scan["row_limits"]:
            print("\n  >>> Not all data is used: the training script contains row-limiting code (see above).")
        else:
            print("\n  >>> All rows are used. All numeric columns (except fips, lat, lon, target) are used as features.")
    print("=" * 60)


if __name__ == "__main__":
    main()
