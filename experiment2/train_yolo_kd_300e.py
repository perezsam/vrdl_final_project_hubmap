"""
HuBMAP 2026: Phase 3 Final Ensemble Run
Fuses Dataset 1 (Expert) and Platinum Dataset 3 (Consensus) into a unified directory.
Initiates the ultimate YOLO training run from a fresh YOLO26s-seg baseline to prevent spatial bias.
"""

import argparse
import logging
import os
import shutil
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def build_unified_dataset(data_root: Path):
    final_dir = data_root / "processed" / "final_dataset"
    images_dir = final_dir / "images" / "train"
    labels_dir = final_dir / "labels" / "train"
    
    # Wipe if exists to ensure clean state
    if final_dir.exists():
        shutil.rmtree(final_dir)
        
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # -----------------------------------------
    # 1. IMPORT EXPERT DATASET 1
    # -----------------------------------------
    meta_df = pd.read_csv(data_root / "hubmap" / "tile_meta.csv")
    d1_tiles = meta_df[meta_df['dataset'] == 1]['id'].tolist()
    
    logging.info(f"Importing {len(d1_tiles)} Expert Dataset 1 tiles...")
    d1_imported = 0
    for tile_id in d1_tiles:
        img_src = data_root / "hubmap" / "train" / f"{tile_id}.tif"
        lbl_src = data_root / "processed" / "yolo_dataset_fold_0" / "train" / "labels" / f"{tile_id}.txt"
        
        # We check fold 0 or fold 1 for the expert label
        if not lbl_src.exists():
            lbl_src = data_root / "processed" / "yolo_dataset_fold_1" / "train" / "labels" / f"{tile_id}.txt"
            
        if img_src.exists() and lbl_src.exists():
            # FIX: Use .absolute() to prevent broken relative symlinks
            os.symlink(img_src.absolute(), images_dir / img_src.name)
            os.symlink(lbl_src.absolute(), labels_dir / lbl_src.name)
            d1_imported += 1

    # -----------------------------------------
    # 2. IMPORT PLATINUM DATASET 3
    # -----------------------------------------
    platinum_dir = data_root / "processed" / "pseudo_labels_final"
    platinum_labels = list(platinum_dir.glob("*.txt"))
    
    logging.info(f"Importing {len(platinum_labels)} Platinum Dataset 3 tiles...")
    d3_imported = 0
    for lbl_src in platinum_labels:
        img_src = data_root / "processed" / "unlabeled_d3" / "images" / f"{lbl_src.stem}.tif"
        
        if img_src.exists():
            # FIX: Use .absolute() to prevent broken relative symlinks
            os.symlink(img_src.absolute(), images_dir / img_src.name)
            os.symlink(lbl_src.absolute(), labels_dir / lbl_src.name)
            d3_imported += 1

    logging.info(f"Unified Dataset built: {d1_imported} Expert + {d3_imported} Platinum.")
    
    # Generate the YAML
    yaml_path = final_dir / "hubmap_final.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"path: {final_dir.absolute()}\n")
        f.write(f"train: images/train\n")
        f.write(f"val: images/train\n")
        f.write(f"names:\n")
        f.write(f"  0: blood_vessel\n")
        
    return yaml_path

def train_final_model(args):
    data_root = Path(args.data_root)
    yaml_path = build_unified_dataset(data_root)

    logging.info(f"Igniting Phase 3 Final Run on GPU {args.device}...")
    
    model = YOLO("yolo26s-seg.pt", task="segment")
    
    model.train(
        data=str(yaml_path),
        project="hubmap_2026_runs",
        name="hubmap_consensus_kd_300e",
        epochs=300, 
        patience=60,
        device=args.device,
        imgsz=1024,
        batch=args.batch,
        optimizer="AdamW",
        lr0=1e-3, 
        lrf=1e-5,
        warmup_epochs=3, 
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=90.0,
        flipud=0.5,
        fliplr=0.5,
        scale=0.1, 
        mosaic=0.5, 
        mixup=0.0,  
        copy_paste=0.0,
        amp=True,
        workers=8
    )
    
    logging.info("=== THE PIPELINE IS COMPLETE ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--device", type=str, default="3", help="Target CUDA device")
    parser.add_argument("--batch", type=int, default=6)
    
    args = parser.parse_args()
    train_final_model(args)