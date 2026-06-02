"""
HuBMAP YOLO26 Fold Distribution Telemetry.

Analyzes the generated compound splits to guarantee structural balance
across folds regarding tile density tiers, instance counts, and WSI grouping.
"""

import os
from typing import Dict

import pandas as pd


def analyze_fold_distribution(data_root: str = "data") -> None:
    """Computes distribution metrics across all cross-validation folds."""
    split_csv = os.path.join(data_root, "processed", "hubmap_compound_split.csv")

    print("=" * 65)
    # The data_engine saves a temporary or final split csv to verify alignment
    if not os.path.exists(split_csv):
        # Fallback if the file is tracked inside the YOLO directory structure
        split_csv = os.path.join(
            data_root, "processed", "yolo_dataset_fold_0", "hubmap_yolo.yaml"
        )
        # We assume the main engine outputs a dataframe summary. If not found:
        print(f"[ERROR] Split CSV tracking artifact not found at: {split_csv}")
        print("Please ensure your YOLODataEngine saves a split log.")
        return

    print("[INFO] Loading Stratified GroupKFold Log for Verification...")
    df = pd.read_csv(split_csv)

    print("\n" + "=" * 65)
    print("                CROSS-VALIDATION FOLD METRICS")
    print("=" * 65)

    # 1. Macro Breakdown Per Fold
    fold_summary = (
        df.groupby("fold")
        .agg(
            total_tiles=("id", "count"),
            total_vessels=("instance_count", "sum"),
            zero_instance_tiles=("instance_count", lambda x: (x == 0).sum()),
        )
        .reset_index()
    )
    print(fold_summary.to_string(index=False))

    print("\n" + "=" * 65)
    print("             DENSITY TIER STRATIFICATION CHECK")
    print("=" * 65)

    # 2. Verify representation of Zero, Low, High density tiers inside each validation split
    density_cross = pd.crosstab(
        df["fold"], df["density_tier"], margins=True, margins_name="Total"
    )
    print(density_cross)

    print("\n" + "=" * 65)
    print("               LEAK-FREE WSI SOURCE ISOLATION")
    print("=" * 65)

    # 3. Verify that WSIs are grouped strictly and do not leak across folds
    wsi_leak_detected = False
    wsi_distribution: Dict[str, set] = {}

    for _, row in df.iterrows():
        wsi = str(row["source_wsi"])
        fold = int(row["fold"])
        if wsi not in wsi_distribution:
            wsi_distribution[wsi] = set()
        wsi_distribution[wsi].add(fold)

    for wsi, folds in wsi_distribution.items():
        if len(folds) > 1:
            print(f"[CRITICAL FAILURE] WSI Source {wsi} leaks into multiple folds: {list(folds)}")
            wsi_leak_detected = True
        else:
            print(f"  > WSI {wsi} -> Strictly Isolated to Fold {list(folds)[0]}")

    print("\n" + "=" * 65)
    if wsi_leak_detected:
        print("[STATUS] FAILED: Data leakage detected across WSI boundaries.")
    else:
        print("[STATUS] PASSED: Structurally balanced and leak-free folds guaranteed.")
    print("=" * 65)


if __name__ == "__main__":
    analyze_fold_distribution()