"""Visual Verification Script for the HuBMAP Dataloader."""
import os
import cv2
import sys
import numpy as np

# Force execution from the repository root
sys.path.append('.')  

from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmdet.registry import DATASETS

# 1. CRITICAL HOTFIX: Force the registry to use MMDetection's scope
init_default_scope('mmdet')

# 2. Explicitly import the transform so the decorator fires
from train import LoadTiffFromFile

def verify_pipeline():
    print("[INFO] Initializing Dataloader Verification...")
    
    cfg = Config.fromfile('configs/cascade_swin_s.py')
    
    try:
        dataset = DATASETS.build(cfg.train_dataloader.dataset)
        print(f"[INFO] Dataset successfully loaded. Total training tiles: {len(dataset)}")
    except Exception as e:
        print(f"\n[FATAL ERROR] Dataset failed to build: {e}")
        return

    output_dir = "data/processed/reports/dataloader_verify"
    os.makedirs(output_dir, exist_ok=True)
    
    for i in range(min(5, len(dataset))):
        item = dataset[i]
        
        # Extract image tensor
        img_tensor = item['inputs']
        img = img_tensor.permute(1, 2, 0).numpy().copy()
        
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        
        # Extract ground truth annotations
        data_sample = item['data_samples']
        bboxes = data_sample.gt_instances.bboxes.tensor.numpy()
        labels = data_sample.gt_instances.labels.numpy()
        
        print(f"\n--- Tile {i} Diagnostics ---")
        print(f"Image Shape: {img.shape}")
        print(f"Pixel Range: Min={img.min()}, Max={img.max()}")
        print(f"Bounding Boxes Found: {len(bboxes)}")
        print(f"Labels Found: {np.unique(labels) if len(labels) > 0 else 'None'}")
        
        # Overlay bounding boxes
        for bbox in bboxes:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
        output_path = os.path.join(output_dir, f"verify_tile_{i}.png")
        cv2.imwrite(output_path, img)
        print(f"Saved visual verification to: {output_path}")

if __name__ == "__main__":
    verify_pipeline()