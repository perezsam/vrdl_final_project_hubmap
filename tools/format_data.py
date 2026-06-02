"""
HuBMAP 2026: Single-Stage YOLO Data Formatter (1st-Place Strategy)
Filters out Dataset 3, deduplicates Dataset 2 (IoU = 1.0), and 
formats for native 3-class YOLO training.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Format HuBMAP data to YOLO 3-class format")
    parser.add_argument("--data_root", type=str, default="data/hubmap", help="Path to raw Kaggle data directory")
    parser.add_argument("--out_dir", type=str, default="data/processed/yolo_dataset", help="Output directory for labels")
    parser.add_argument("--img_size", type=int, default=512, help="Original WSI tile size")
    return parser.parse_args()


def get_binary_mask(coords: list, shape: tuple) -> np.ndarray:
    """Rasterizes polygon coordinates into a binary mask for IoU calculation."""
    mask = np.zeros(shape, dtype=np.uint8)
    pts = np.array(coords, np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 1)
    return mask


def compute_mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    """Computes exact pixel-level Intersection over Union between two binary masks."""
    intersection = np.logical_and(m1, m2).sum()
    if intersection == 0:
        return 0.0
    union = np.logical_or(m1, m2).sum()
    return intersection / union


def deduplicate_dataset_2(annotations: list, img_size: int) -> list:
    """
    Mirrors the 1st-place drop_duplicates.py logic.
    Removes fully overlapping polygons (IoU = 1.0) to prevent noisy gradients.
    """
    if not annotations:
        return []

    masks = [get_binary_mask(ann["coordinates"][0], (img_size, img_size)) for ann in annotations]
    n = len(masks)
    ious = {}

    # Pre-compute pairwise IoUs
    for i in range(n):
        for j in range(i + 1, n):
            ious[(i, j)] = compute_mask_iou(masks[i], masks[j])

    valid_inds = set()
    for candidate in range(n):
        if len(valid_inds) == 0:
            valid_inds.add(candidate)
        else:
            is_unique = True
            for valid_ind in valid_inds:
                key = (valid_ind, candidate) if valid_ind < candidate else (candidate, valid_ind)
                # Using 0.999 to account for minor float precision artifacts during rasterization
                if ious[key] >= 0.999:
                    is_unique = False
                    break
            
            if is_unique:
                valid_inds.add(candidate)

    return [annotations[i] for i in valid_inds]


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    
    labels_dir = out_dir / "labels" / "train"
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    meta_path = data_root / "tile_meta.csv"
    poly_path = data_root / "polygons.jsonl"
    
    # 1. Map WSI tiles to their source dataset (1, 2, or 3)
    tile_to_dataset = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tile_to_dataset[row["id"]] = int(row["dataset"])
            
    # Class mapping for native 3-class spatial awareness
    class_map = {
        "blood_vessel": 0,
        "glomerulus": 1,
        "unsure": 2
    }
    
    total_tiles_processed = 0
    total_valid_anns = 0
    total_duplicates_dropped = 0
    
    # 2. Stream JSONL and process allowed datasets
    with open(poly_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        
    for line in tqdm(lines, desc="Formatting YOLO Labels"):
        data = json.loads(line)
        tile_id = data["id"]
        
        ds_id = tile_to_dataset.get(tile_id, -1)
        
        # EXCLUDE Dataset 3 (Unlabeled / Pseudo-labels)
        if ds_id not in [1, 2]:
            continue
            
        annotations = data["annotations"]
        original_count = len(annotations)
        
        # 3. Apply strict deduplication for Dataset 2 only
        if ds_id == 2:
            annotations = deduplicate_dataset_2(annotations, args.img_size)
            total_duplicates_dropped += (original_count - len(annotations))
            
        # 4. Normalize and format for YOLO
        yolo_strings = []
        for ann in annotations:
            cls_name = ann["type"]
            if cls_name not in class_map:
                continue
                
            cls_id = class_map[cls_name]
            coords = ann["coordinates"][0]
            
            # Normalize to [0, 1] relative to image size
            norm_coords = []
            for x, y in coords:
                norm_x = max(0.0, min(1.0, x / args.img_size))
                norm_y = max(0.0, min(1.0, y / args.img_size))
                norm_coords.extend([f"{norm_x:.6f}", f"{norm_y:.6f}"])
                
            # Valid polygons require at least 3 points (6 coordinate values)
            if len(norm_coords) >= 6:
                yolo_strings.append(f"{cls_id} {' '.join(norm_coords)}")
                total_valid_anns += 1
        
        # 5. Export .txt file
        if yolo_strings:
            out_txt = labels_dir / f"{tile_id}.txt"
            with open(out_txt, "w") as out_f:
                out_f.write("\n".join(yolo_strings) + "\n")
            total_tiles_processed += 1
            
    print("\n" + "="*50)
    print("=== DATA FOUNDATION COMPLETE ===")
    print("="*50)
    print(f"Tiles Processed (D1 + D2):    {total_tiles_processed}")
    print(f"Valid YOLO Instances Written: {total_valid_anns}")
    print(f"D2 Identical Polygons Dropped:{total_duplicates_dropped}")


if __name__ == "__main__":
    main()