"""
HuBMAP 2026: Phase 1B YOLO Stage 2 Fine-Tuning
Freezes the backbone and fine-tunes the segmentation head strictly on Dataset 1 expert labels.
"""

import argparse
import logging
from pathlib import Path
import pandas as pd
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

def enforce_expert_dataset_purity(data_root: Path, fold: int) -> Path:
    """
    Dynamically generates a train_stage2.txt manifest containing ONLY Dataset 1 tiles.
    Guarantees the fine-tuning phase is perfectly isolated from Dataset 2 noise.
    """
    logging.info(f"Purifying training stream for Fold {fold}: Dataset 1 exclusively...")
    
    meta_path = data_root / "hubmap" / "tile_meta.csv"
    fold_dir = data_root / "processed" / f"yolo_dataset_fold_{fold}"
    train_img_dir = fold_dir / "train" / "images"
    
    meta_df = pd.read_csv(meta_path)
    available_images = [f.stem for f in train_img_dir.glob("*.tif")]
    train_df = meta_df[meta_df['id'].isin(available_images)]
    
    # Isolate D1 entirely
    d1_tiles = train_df[train_df['dataset'] == 1]['id'].tolist()
    
    txt_path = fold_dir / "train_stage2.txt"
    with open(txt_path, "w") as f:
        for tile in d1_tiles:
            f.write(f"./train/images/{tile}.tif\n")
            
    logging.info(f"Stage 2 manifest generated with {len(d1_tiles)} pure expert tiles.")
    
    yaml_path = fold_dir / "hubmap_yolo_stage2.yaml"
    with open(fold_dir / "hubmap_yolo.yaml", 'r') as f:
        yaml_content = f.read()
    
    # Point the YAML specifically to the purified D1 text file
    yaml_content = yaml_content.replace('train: train.txt', 'train: train_stage2.txt')
    yaml_content = yaml_content.replace('train: train/images', 'train: train_stage2.txt')
    
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
        
    return yaml_path

def train_yolo_stage2(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root)
    stage1_weights = Path(f"runs/segment/hubmap_2026_runs/yolo_stage1_fold{args.fold}/weights/best.pt")
    
    if not stage1_weights.exists():
        raise FileNotFoundError(f"Stage 1 weights missing at {stage1_weights}. Run Phase 1A first.")

    yaml_path = enforce_expert_dataset_purity(data_root, args.fold)

    logging.info(f"Loading Stage 1 baseline for Stage 2 Expert Fine-Tuning...")
    model = YOLO(str(stage1_weights), task="segment")
    
    # Hardware profile: 1024px, batch 6. 
    # freeze=10 locks the YOLOv8/26 backbone, allowing only the neck/head to update
    model.train(
        data=str(yaml_path),
        project="hubmap_2026_runs",
        name=f"yolo_stage2_fold{args.fold}",
        epochs=150, 
        patience=30,
        device=args.device,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="AdamW",
        lr0=1e-4, # 10x reduction for fine-tuning
        lrf=1e-5,
        warmup_epochs=0, # No warmup needed, weights are already stable
        freeze=10, 
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=90.0,
        flipud=0.5,
        fliplr=0.5,
        scale=0.0, # Disable scaling for fine-tuning precision
        mosaic=0.0,
        mixup=0.0,  
        copy_paste=0.0, # Disable copy-paste to maintain pure spatial reality
        amp=True,
        cache=False,
        workers=8
    )
    
    logging.info("=== Phase 1B Stage 2 Complete ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", type=str, default="2")
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=6)
    
    args = parser.parse_args()
    train_yolo_stage2(args)