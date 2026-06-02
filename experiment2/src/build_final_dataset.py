"""
HuBMAP 2026: Phase 3 Data Staging (High-Recall Architecture)
Fuses D1, D2 (from original folds), and Platinum D3 into a unified directory.
Bypasses tile_meta.csv to prevent data starvation and maximize edge-case recall.
"""

import argparse
import logging
import os
import shutil
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def build_unified_dataset(args):
    data_root = Path(args.data_root)
    final_dir = data_root / "processed" / "final_dataset"
    images_dir = final_dir / "images" / "train"
    labels_dir = final_dir / "labels" / "train"
    
    if final_dir.exists():
        logging.info("Wiping existing final_dataset directory for a clean build...")
        shutil.rmtree(final_dir)
        
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    imported_d1_d2 = 0
    d1_d2_duplicates_skipped = 0

    # -----------------------------------------
    # 1. IMPORT DATASET 1 & 2 (TRAIN + VAL)
    # -----------------------------------------
    logging.info("Importing D1 and D2 from original Phase 1 folds...")
    folds = ["yolo_dataset_fold_0", "yolo_dataset_fold_1"]
    splits = ["train", "val"]

    for fold in folds:
        for split in splits:
            fold_img_dir = data_root / "processed" / fold / split / "images"
            fold_lbl_dir = data_root / "processed" / fold / split / "labels"
            
            if not fold_img_dir.exists():
                continue
                
            for img_src in fold_img_dir.glob("*.tif"):
                lbl_src = fold_lbl_dir / f"{img_src.stem}.txt"
                
                dest_img = images_dir / img_src.name
                dest_lbl = labels_dir / lbl_src.name
                
                if img_src.exists() and lbl_src.exists():
                    # Collision Guard: Folds overlap. If already linked, skip.
                    if dest_img.exists():
                        d1_d2_duplicates_skipped += 1
                        continue
                        
                    os.symlink(img_src.absolute(), dest_img)
                    os.symlink(lbl_src.absolute(), dest_lbl)
                    imported_d1_d2 += 1

    # -----------------------------------------
    # 2. IMPORT PLATINUM DATASET 3
    # -----------------------------------------
    platinum_dir = data_root / "processed" / "pseudo_labels_final"
    platinum_labels = list(platinum_dir.glob("*.txt"))
    
    logging.info("Importing Platinum Dataset 3 pseudo-labels...")
    imported_d3 = 0
    d3_overlaps_skipped = 0
    
    for lbl_src in platinum_labels:
        img_src = data_root / "processed" / "unlabeled_d3" / "images" / f"{lbl_src.stem}.tif"
        
        dest_img = images_dir / img_src.name
        dest_lbl = labels_dir / lbl_src.name
        
        if img_src.exists():
            if dest_img.exists():
                # Preserve Expert/Noisy label if D3 overlap occurs
                d3_overlaps_skipped += 1
                continue
                
            os.symlink(img_src.absolute(), dest_img)
            os.symlink(lbl_src.absolute(), dest_lbl)
            imported_d3 += 1

    logging.info(f"Unified Dataset built:")
    logging.info(f" - Expert/Noisy (D1+D2): {imported_d1_d2} tiles (Skipped {d1_d2_duplicates_skipped} fold overlaps)")
    logging.info(f" - Platinum (D3): {imported_d3} tiles (Skipped {d3_overlaps_skipped} D3 overlaps)")
    logging.info(f" - Total Final Tiles: {imported_d1_d2 + imported_d3}")
    
    # Generate the YAML
    yaml_path = final_dir / "hubmap_final.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"path: {final_dir.absolute()}\n")
        f.write(f"train: images/train\n")
        f.write(f"val: images/train\n")
        f.write(f"names:\n")
        f.write(f"  0: blood_vessel\n")
        
    logging.info(f"=== DATASET READY. YAML saved to {yaml_path} ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    args = parser.parse_args()
    build_unified_dataset(args)