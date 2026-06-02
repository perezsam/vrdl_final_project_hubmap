"""
HuBMAP 2026: Phase 2 Quality Assurance Visualizer
Randomly samples generated Dataset 3 pseudo-labels and overlays them on raw tissue tiles for expert review.
"""

import argparse
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

def verify_pseudo_labels(args):
    d3_img_dir = Path(args.data_root) / "hubmap" / "train"
    label_dir = Path(args.data_root) / "processed" / f"pseudo_labels_fold{args.fold}"
    save_dir = Path("runs/qa_visuals")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all tiles that actually have surviving pseudo-labels
    label_files = list(label_dir.glob("*.txt"))
    if not label_files:
        print(f"[ERROR] No pseudo-labels found in {label_dir}")
        return
        
    print(f"[INFO] Found {len(label_files)} tiles with purified pseudo-labels. Sampling {args.samples}...")
    
    # Randomly sample to avoid selection bias
    sampled_files = random.sample(label_files, min(args.samples, len(label_files)))
    
    # Create a Matplotlib grid
    cols = 3
    rows = (len(sampled_files) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(18, 6 * rows))
    axes = axes.flatten()
    
    for idx, txt_path in enumerate(sampled_files):
        img_id = txt_path.stem
        img_path = d3_img_dir / f"{img_id}.tif"
        
        # Load raw image
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        
        # Create a transparent mask overlay
        overlay = img_rgb.copy()
        
        # Parse the YOLO txt file
        with open(txt_path, "r") as f:
            lines = f.readlines()
            
        vessel_count = 0
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
                
            # Parts format: class_id x1 y1 x2 y2 ...
            coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
            
            # Denormalize [0, 1] back to pixel coordinates
            coords[:, 0] *= w
            coords[:, 1] *= h
            poly = np.int32([coords])
            
            # Draw semi-transparent cyan fill and solid boundary
            cv2.fillPoly(overlay, poly, color=(0, 255, 255)) 
            cv2.polylines(img_rgb, poly, isClosed=True, color=(0, 200, 255), thickness=2)
            vessel_count += 1
            
        # Blend the overlay for the final image (Alpha=0.3)
        cv2.addWeighted(overlay, 0.3, img_rgb, 0.7, 0, img_rgb)
        
        # Plot
        ax = axes[idx]
        ax.imshow(img_rgb)
        ax.axis("off")
        ax.set_title(f"Tile ID: {img_id}\nPurified Vessels: {vessel_count}", fontsize=10, weight='bold')

    # Turn off unused axes
    for idx in range(len(sampled_files), len(axes)):
        axes[idx].axis("off")
        
    plt.tight_layout()
    out_path = save_dir / f"pseudo_label_qa_fold{args.fold}.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[SUCCESS] QA Grid saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--samples", type=int, default=6, help="Number of random tiles to verify")
    
    args = parser.parse_args()
    verify_pseudo_labels(args)