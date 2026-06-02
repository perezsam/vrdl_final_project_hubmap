"""
HuBMAP WSI Fingerprinting & Leakage Matrix Profiler.
Maps the biological distribution of Dataset 1, Dataset 2, and Glomerulus densities across all WSIs.
"""

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def generate_wsi_matrix(data_root: str = "data"):
    print("\n[INFO] Initializing Deep WSI Fingerprint Analysis...")
    
    meta_path = os.path.join(data_root, "hubmap", "tile_meta.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Cannot find {meta_path}. Check your data paths.")
        
    df = pd.read_csv(meta_path)
    
    # 1. The Dataset Isolation Matrix
    # We need to know EXACTLY which WSI contains which datasets.
    wsi_dataset_matrix = pd.crosstab(df['source_wsi'], df['dataset'], margins=True, margins_name="Total Tiles")
    
    print("\n=======================================================")
    print("   THE KAGGLE WSI LEAKAGE MATRIX (TRAIN FOLDER)")
    print("=======================================================")
    print(wsi_dataset_matrix.to_string())
    print("=======================================================\n")
    
    # Identify the True "Gold Standard" WSIs
    # WSIs that have Dataset 1 tiles are the ONLY candidates for our Pseudo-Private Validation set
    gold_candidates = df[df['dataset'] == 1]['source_wsi'].unique()
    print(f"[MATHEMATICAL INSIGHT] Only WSIs {list(gold_candidates)} can be used for Validation.")
    
    # 2. Visual Reporting Engine
    reports_dir = os.path.join(data_root, "processed", "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    # Drop the 'Total Tiles' row for the plot
    plot_df = wsi_dataset_matrix.drop("Total Tiles", axis=0)
    if "Total Tiles" in plot_df.columns:
        plot_df = plot_df.drop("Total Tiles", axis=1)
        
    # Plot Stacked Bar for Dataset Distribution
    plot_df.plot(kind='bar', stacked=True, colormap='viridis', figsize=(10, 6))
    plt.title('WSI Fingerprint: Expert (1) vs. Sparse (2) Annotations')
    plt.xlabel('Whole Slide Image (WSI) ID')
    plt.ylabel('Number of Tiles')
    plt.legend(title='Dataset Type', labels=['Dataset 1 (Expert)', 'Dataset 2 (Sparse)'])
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    dist_plot_path = os.path.join(reports_dir, 'wsi_dataset_distribution.png')
    plt.savefig(dist_plot_path)
    print(f"[INFO] WSI Distribution Plot saved to: {dist_plot_path}")
    
    # If running MobaXterm with X11, this will pop up. If it hangs, just comment it out.
    try:
        plt.show(block=False)
        plt.pause(3)
        plt.close()
    except:
        pass

if __name__ == "__main__":
    generate_wsi_matrix()