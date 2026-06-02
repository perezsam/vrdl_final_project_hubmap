"""
HuBMAP 2026: Phase 1A YOLO Stage 1 Training
Target: RTX A4000 (16GB VRAM) Optimization
Implements dynamic 3:5 D1/D2 sampling and Ultralytics training execution.
"""

import argparse
import logging
import os
import random
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)

def enforce_mixed_sampling_ratio(data_root: Path, fold: int) -> None:
    """
    Dynamically generates a train.txt file for Ultralytics that physically 
    enforces the 3:5 (Dataset 1 : Dataset 2) sampling ratio.
    """
    logging.info(f"Enforcing 3:5 D1/D2 Sampling Ratio for Fold {fold}...")
    
    meta_path = data_root / "hubmap" / "tile_meta.csv"
    fold_dir = data_root / "processed" / f"yolo_dataset_fold_{fold}"
    train_img_dir = fold_dir / "train" / "images"
    
    meta_df = pd.read_csv(meta_path)
    
    # Get all actual images currently residing in the Fold's train directory
    available_images = [f.stem for f in train_img_dir.glob("*.tif")]
    train_df = meta_df[meta_df['id'].isin(available_images)]
    
    d1_tiles = train_df[train_df['dataset'] == 1]['id'].tolist()
    d2_tiles = train_df[train_df['dataset'] == 2]['id'].tolist()
    
    logging.info(f"Base inventory: {len(d1_tiles)} D1 tiles, {len(d2_tiles)} D2 tiles.")
    
    # Calculate target sizes to enforce exact 3:5 ratio
    # Ratio: 3 parts D1 to 5 parts D2
    target_d1 = len(d1_tiles)
    target_d2 = int((target_d1 / 3.0) * 5.0)
    
    # Randomly sample D2 with replacement if we need to upsample, or downsample if we have too many
    sampled_d2 = random.choices(d2_tiles, k=target_d2)
    
    final_train_list = d1_tiles + sampled_d2
    random.shuffle(final_train_list)
    
    # Write the custom training manifest
    txt_path = fold_dir / "train.txt"
    with open(txt_path, "w") as f:
        for tile in final_train_list:
            f.write(f"./train/images/{tile}.tif\n")
            
    logging.info(f"Generated strict ratio manifest: {target_d1} D1 tiles + {target_d2} D2 tiles = {len(final_train_list)} total.")
    
    # Update the YAML to point to the txt file instead of the directory
    yaml_path = fold_dir / "hubmap_yolo.yaml"
    with open(yaml_path, 'r') as f:
        yaml_content = f.read()
    
    yaml_content = yaml_content.replace('train: train/images', 'train: train.txt')
    
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

def train_yolo_stage1(args: argparse.Namespace) -> None:
    """Executes the Phase 1A YOLO binary extraction training."""
    data_root = Path(args.data_root)
    fold_dir = data_root / "processed" / f"yolo_dataset_fold_{args.fold}"
    yaml_path = fold_dir / "hubmap_yolo.yaml"
    
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML config not found at {yaml_path}. Run Phase 1 Data Engine first.")

    # Apply strict batch ratio
    enforce_mixed_sampling_ratio(data_root, args.fold)

    logging.info(f"Initializing YOLO26s-seg Stage 1 Pre-training on GPU {args.device}...")
    
    # ABSOLUTE FIX: Point directly to the downloaded local segmentation weights
    # Explicitly define task='segment' to prevent fallback to bounding boxes
    model = YOLO("./yolo26s-seg.pt", task="segment")
    
    # Execute Training
    # Hardware profile: 16GB VRAM (A4000) -> 640px, batch 8 (auto-accumulates to nbs 64)
    model.train(
        data=str(yaml_path),
        project="hubmap_2026_runs",
        name=f"yolo_stage1_fold{args.fold}",
        epochs=75,
        patience=20,
        device=args.device,
        imgsz=args.imgsz,
        batch=args.batch,
        optimizer="AdamW",
        lr0=3e-4,
        lrf=1e-5, # Cosine annealing
        warmup_epochs=5,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=90.0,
        flipud=0.5,
        fliplr=0.5,
        scale=0.5, # Random scale [0.5, 2.0]
        mosaic=0.0, # Disable mosaic, historically bad for dense vessel topology
        mixup=0.0,  # 5th place finding: mixup hurts
        copy_paste=0.3,
        amp=True, # FP16 mixed precision mandatory for 16GB
        cache=False,
        workers=8
    )
    
    logging.info("=== Phase 1A Stage 1 Complete ===")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HuBMAP YOLO Stage 1 Training Engine")
    parser.add_argument("--data_root", type=str, default="data", help="Root data directory")
    parser.add_argument("--fold", type=int, default=0, help="Fold to train on (0 or 1)")
    parser.add_argument("--device", type=str, default="2", help="CUDA device index (e.g., '2' or '2,3')")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution (640 for 16GB VRAM)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size per GPU (8 for 16GB VRAM)")
    # parser.add_argument("--accumulate", type=int, default=4, help="Gradient accumulation steps")
    
    args = parser.parse_args()
    train_yolo_stage1(args)