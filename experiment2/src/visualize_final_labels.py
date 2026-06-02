"""
HuBMAP 2026: Phase 3 Final Consensus Visualizer
Randomly samples the final fused "Platinum" Dataset 3 labels and overlays them on raw tissue tiles.
"""

import argparse
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

def verify_final_labels(args):
    d3_img_dir = Path(args.data_root) / "hubmap" / "train"
    label_dir = Path(args.data_root) / "processed" / "pseudo_labels_final"
    save_dir = Path("runs/qa_visuals")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    label_files = list(label_dir.glob("*.txt"))
    if not label_files:
        print(f"[ERROR] No final consensus labels found in {label_dir}. Did you run fuse_consensus_labels.py?")
        return
        
    print(f"[INFO] Found {len(label_files)} tiles with Platinum Consensus labels. Sampling {args.samples}...")
    
    sampled_files = random.sample(label_files, min(args.samples, len(label_files)))
    
    cols = 3
    rows = (len(sampled_files) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(18, 6 * rows))
    axes = axes.flatten()
    
    for idx, txt_path in enumerate(sampled_files):
        img_id = txt_path.stem
        img_path = d3_img_dir / f"{img_id}.tif"
        
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        
        overlay = img_rgb.copy()
        
        with open(txt_path, "r") as f:
            lines = f.readlines()
            
        vessel_count = 0
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
                
            coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= w
            coords[:, 1] *= h
            poly = np.int32([coords])
            
            # Paint it green this time to celebrate the final consensus!
            cv2.fillPoly(overlay, poly, color=(0, 255, 127)) 
            cv2.polylines(img_rgb, poly, isClosed=True, color=(0, 230, 118), thickness=2)
            vessel_count += 1
            
        cv2.addWeighted(overlay, 0.3, img_rgb, 0.7, 0, img_rgb)
        
        ax = axes[idx]
        ax.imshow(img_rgb)
        ax.axis("off")
        ax.set_title(f"Tile ID: {img_id}\nPlatinum Vessels: {vessel_count}", fontsize=10, weight='bold')

    for idx in range(len(sampled_files), len(axes)):
        axes[idx].axis("off")
        
    plt.tight_layout()
    out_path = save_dir / "final_consensus_qa.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"[SUCCESS] Final QA Grid saved beautifully to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--samples", type=int, default=9, help="Number of random tiles to verify")
    
    args = parser.parse_args()
    verify_final_labels(args)