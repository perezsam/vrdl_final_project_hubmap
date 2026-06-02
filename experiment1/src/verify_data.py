"""
HuBMAP YOLO26 Data Verification Engine.

Visually validates that normalized polygon coordinates in YOLO .txt labels
perfectly align with the anatomical structures in the .tif images.
"""

import glob
import os
import random

import cv2
import numpy as np


def verify_yolo_labels(fold: int = 0, num_samples: int = 5, img_size: int = 512) -> None:
    """Samples YOLO formatted data and plots polygons to verify normalization."""
    
    base_dir = f"data/processed/yolo_dataset_fold_{fold}/train"
    img_dir = os.path.join(base_dir, "images")
    lbl_dir = os.path.join(base_dir, "labels")
    
    out_dir = "data/processed/reports/yolo_verify"
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n[INFO] Initializing Visual Sanity Check for Fold {fold}...")
    
    # Grab all labels that actually have vessels (ignore hard negatives for this test)
    label_files = [f for f in glob.glob(os.path.join(lbl_dir, "*.txt")) if os.path.getsize(f) > 0]
    
    if not label_files:
        print("[FATAL] No populated label files found. Did the data engine fail?")
        return

    # Sample randomly
    sampled_files = random.sample(label_files, min(num_samples, len(label_files)))

    for i, lbl_path in enumerate(sampled_files):
        tile_id = os.path.splitext(os.path.basename(lbl_path))[0]
        img_path = os.path.join(img_dir, f"{tile_id}.tif")

        if not os.path.exists(img_path):
            print(f"[WARNING] Missing image for label: {tile_id}")
            continue

        # Load image (OpenCV loads TIFFs in BGR by default)
        img = cv2.imread(img_path)
        if img is None:
            print(f"[WARNING] Unreadable TIFF: {img_path}")
            continue

        # Parse YOLO txt file
        polygons_found = 0
        with open(lbl_path, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            # class_id = int(parts[0])  # Always 0 for us
            coords = np.array(parts[1:], dtype=float)
            
            # Denormalize from 0.0-1.0 back to 0-512 pixel space
            coords = (coords * img_size).astype(np.int32)
            
            # Reshape into (N, 1, 2) for OpenCV polylines
            pts = coords.reshape((-1, 1, 2))
            
            # Draw a bright green polygon contour
            cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            polygons_found += 1

        # Save the verification artifact
        out_path = os.path.join(out_dir, f"verify_{tile_id}.jpg")
        cv2.imwrite(out_path, img)
        
        print(f"--- Tile: {tile_id} ---")
        print(f"  > Polygons Plotted: {polygons_found}")
        print(f"  > Saved to: {out_path}")

    print(f"\n[SUCCESS] Visual verification complete. Please inspect {out_dir}")


if __name__ == "__main__":
    # Test on Fold 0 by default
    verify_yolo_labels(fold=0, num_samples=5)