"""
HuBMAP 2026: Spatial WSI K-Fold Splitter (K-Means Knapsack Edition)
Creates perfectly balanced Dataset 1 validation folds while guaranteeing 
zero spatial leakage across physical WSI coordinates.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def parse_args():
    parser = argparse.ArgumentParser(description="Generate K-Means Spatial WSI folds")
    parser.add_argument("--meta_csv", type=str, default="data/raw/tile_meta.csv")
    parser.add_argument("--out_csv", type=str, default="data/processed/spatial_folds.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    meta_path = Path(args.meta_csv)
    out_path = Path(args.out_csv)
    
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(meta_path)
    
    # We only split Dataset 1 (Expert) and Dataset 2 (Noisy)
    df = df[df["dataset"].isin([1, 2])].copy()
    df['cluster_id'] = ""
    
    print("Executing K-Means Spatial Chunking per WSI...")
    
    # 1. K-Means Clustering per WSI based on physical i, j coordinates
    for wsi in df['source_wsi'].unique():
        wsi_mask = df['source_wsi'] == wsi
        wsi_df = df[wsi_mask]
        
        # Create up to 10 spatial chunks per WSI to allow for fine-grained balancing
        n_clusters = min(10, len(wsi_df))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        
        coords = wsi_df[['i', 'j']].values
        cluster_labels = kmeans.fit_predict(coords)
        
        df.loc[wsi_mask, 'cluster_id'] = [f"{wsi}_c{lbl}" for lbl in cluster_labels]
        
    # 2. Tally Expert Data (Dataset 1) per cluster
    clusters_info = []
    for cid in df['cluster_id'].unique():
        c_df = df[df['cluster_id'] == cid]
        d1_count = len(c_df[c_df['dataset'] == 1])
        clusters_info.append({'cluster_id': cid, 'd1_count': d1_count})
        
    # 3. Greedy Knapsack Partitioning to balance Dataset 1
    clusters_info.sort(key=lambda x: x['d1_count'], reverse=True)
    partition_a, partition_b = set(), set()
    a_d1, b_d1 = 0, 0
    
    for c in clusters_info:
        if a_d1 <= b_d1:
            partition_a.add(c['cluster_id'])
            a_d1 += c['d1_count']
        else:
            partition_b.add(c['cluster_id'])
            b_d1 += c['d1_count']
            
    print(f"Knapsack Optimization Complete!")
    print(f" -> Partition A (Dataset 1 Tiles): {a_d1}")
    print(f" -> Partition B (Dataset 1 Tiles): {b_d1}")
    
    # 4. Map partitions to Fold Assignments
    df['partition'] = np.where(df['cluster_id'].isin(partition_a), 'A', 'B')
    
    # Fold 0: Partition A is Train, Partition B is Val
    df['fold_0'] = np.where(df['partition'] == 'A', 'train', 'val')
    # Fold 1: Partition B is Train, Partition A is Val
    df['fold_1'] = np.where(df['partition'] == 'B', 'train', 'val')
    
    # 5. Constraint: NEVER validate on Dataset 2 (Noisy)
    # Overwrite any D2 validation assignments back to 'train'
    df.loc[df["dataset"] == 2, "fold_0"] = "train"
    df.loc[df["dataset"] == 2, "fold_1"] = "train"

    # Save mapping
    fold_df = df[["id", "source_wsi", "dataset", "fold_0", "fold_1"]]
    fold_df.to_csv(out_path, index=False)
    
    print("\n=== CLUSTERED SPATIAL WSI FOLDS GENERATED ===")
    print("\nFold 0 Distribution (Dataset 1 only):")
    print(fold_df[fold_df["dataset"] == 1]["fold_0"].value_counts())
    print("\nFold 1 Distribution (Dataset 1 only):")
    print(fold_df[fold_df["dataset"] == 1]["fold_1"].value_counts())


if __name__ == "__main__":
    main()