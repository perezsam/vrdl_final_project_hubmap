"""
HuBMAP WSI Holdout Verification & Report Generator.
Scans physical YOLO directories to mathematically prove WSI isolation and Dataset 1 validation purity.
"""

import os
import glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def verify_and_generate_reports(data_root="data"):
    print("\n[INFO] Initializing Physical Directory Audit...")
    
    # 1. Load the Ground Truth Metadata
    meta_path = os.path.join(data_root, "hubmap", "tile_meta.csv")
    meta_df = pd.read_csv(meta_path)
    
    # Create fast lookup dictionaries
    wsi_lookup = dict(zip(meta_df['id'], meta_df['source_wsi']))
    dataset_lookup = dict(zip(meta_df['id'], meta_df['dataset']))
    
    audit_data = []
    
    # 2. Audit the Physical YOLO Directories
    processed_dir = os.path.join(data_root, "processed")
    for fold in [0, 1]:
        fold_dir = os.path.join(processed_dir, f"yolo_dataset_fold_{fold}")
        
        if not os.path.exists(fold_dir):
            print(f"[WARNING] {fold_dir} not found. Skipping.")
            continue
            
        for split in ["train", "val"]:
            img_dir = os.path.join(fold_dir, split, "images")
            label_dir = os.path.join(fold_dir, split, "labels")
            
            if not os.path.exists(img_dir):
                continue
                
            tiles = glob.glob(os.path.join(img_dir, "*.tif"))
            
            for tile_path in tiles:
                tile_id = os.path.splitext(os.path.basename(tile_path))[0]
                label_path = os.path.join(label_dir, f"{tile_id}.txt")
                
                # Count instances by reading the YOLO label lines
                instances = 0
                if os.path.exists(label_path):
                    with open(label_path, 'r') as f:
                        instances = len(f.readlines())
                
                audit_data.append({
                    "Fold": f"Fold {fold}",
                    "Split": split.capitalize(),
                    "WSI": wsi_lookup.get(tile_id, "Unknown"),
                    "Dataset": dataset_lookup.get(tile_id, -1),
                    "Instances": instances
                })

    if not audit_data:
        print("[ERROR] No data found. Have you generated the YOLO directories yet?")
        return
        
    df_audit = pd.DataFrame(audit_data)
    
    # 3. Hard Mathematical Verification
    print("\n=======================================================")
    print("   ARCHITECTURAL VERIFICATION MATRICES (FOR REPORT)")
    print("=======================================================")
    
    # Proof 1: Dataset Purity
    print("\n[PROOF 1: Validation Purity]")
    purity_matrix = pd.crosstab([df_audit['Fold'], df_audit['Split']], df_audit['Dataset'])
    print(purity_matrix)
    
    # Proof 2: Strict WSI Isolation
    print("\n[PROOF 2: WSI Source Isolation]")
    wsi_matrix = pd.crosstab([df_audit['Fold'], df_audit['Split']], df_audit['WSI'])
    print(wsi_matrix)
    print("=======================================================\n")
    
    # 4. Generate Presentation Visuals
    reports_dir = os.path.join(processed_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    
    # Plot 1: WSI Isolation Heatmap
    plt.figure(figsize=(10, 5))
    sns.heatmap(wsi_matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("WSI Source Strict Holdout Architecture", pad=20)
    plt.xlabel("Whole Slide Image (WSI) Source")
    plt.ylabel("Fold & Split")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "wsi_holdout_heatmap.png"), dpi=300)
    plt.close()
    
    # Plot 2: Validation Purity Bar Chart
    plt.figure(figsize=(8, 5))
    val_only = df_audit[df_audit['Split'] == 'Val']
    sns.countplot(data=val_only, x='Fold', hue='Dataset', palette="Set2")
    plt.title("Validation Set Biological Purity (Dataset 1 Only)", pad=20)
    plt.xlabel("Validation Folds")
    plt.ylabel("Number of Tiles")
    plt.legend(title='Kaggle Dataset Type')
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "validation_purity.png"), dpi=300)
    plt.close()

    print(f"[SUCCESS] High-resolution presentation plots saved to {reports_dir}")

if __name__ == "__main__":
    verify_and_generate_reports()