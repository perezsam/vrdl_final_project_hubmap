"""
HuBMAP 2026: Intermediate DataLoader Visualizer
Tests the geometric integrity of the HubmapDataset and the 3:5 RatioBatchSampler.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

# Ensure the src directory is in the path to import our modules
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.datasets.hubmap_dataset import HubmapDataset
from src.datasets.samplers import RatioBatchSampler


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize DataLoader output")
    parser.add_argument("--images_dir", type=str, default="data/raw/train", help="Raw images directory")
    parser.add_argument("--labels_dir", type=str, default="data/processed/labels/train", help="Processed labels")
    parser.add_argument("--meta_csv", type=str, default="data/raw/tile_meta.csv", help="Metadata CSV")
    return parser.parse_args()


def build_sampler_indices(dataset: HubmapDataset, meta_csv: Path):
    """Maps dataset indices to Dataset 1 or Dataset 2 for the Ratio Sampler."""
    tile_to_ds = {}
    with open(meta_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tile_to_ds[row["id"]] = int(row["dataset"])

    d1_indices = []
    d2_indices = []

    for idx, img_path in enumerate(dataset.image_paths):
        tile_id = img_path.stem
        ds_id = tile_to_ds.get(tile_id, -1)
        if ds_id == 1:
            d1_indices.append(idx)
        elif ds_id == 2:
            d2_indices.append(idx)

    return d1_indices, d2_indices

def visualize_batch(images, targets):
    """Plots a single batch of 8 images (3 D1 + 5 D2) with boxes and masks."""
    batch_size = len(images)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    class_colors = {
        1: (1.0, 0.0, 0.0),  # Red: blood_vessel
        2: (0.0, 1.0, 0.0),  # Green: glomerulus
        3: (1.0, 1.0, 0.0)   # Yellow: unsure
    }

    for i in range(batch_size):
        ax = axes[i]
        
        # Convert image tensor [C, H, W] back to numpy [H, W, C]
        img_np = images[i].permute(1, 2, 0).numpy()
        ax.imshow(img_np)
        
        boxes = targets[i]["boxes"].numpy()
        masks = targets[i]["masks"].numpy()
        labels = targets[i]["labels"].numpy()

        for j in range(len(boxes)):
            box = boxes[j]
            mask = masks[j]
            lbl = labels[j]
            color = class_colors.get(lbl, (1.0, 1.0, 1.0))

            # Draw Bounding Box
            rect = patches.Rectangle(
                (box[0], box[1]), box[2] - box[0], box[3] - box[1],
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)

            # Overlay Mask (RGBA approach - perfectly handles 2D to 3D mapping)
            # Create a blank RGBA canvas
            overlay = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.float32)
            # Apply color to the RGB channels where the mask is 1
            overlay[mask == 1, :3] = color
            # Apply 40% opacity to the Alpha channel where the mask is 1
            overlay[mask == 1, 3] = 0.4 
            
            ax.imshow(overlay)

        ax.set_title(f"Tile {i+1} | {len(boxes)} Instances", fontweight="bold")
        ax.axis('off')

    plt.tight_layout()
    plt.savefig("data/processed/dataloader_test.png", dpi=300)
    print("\n[SUCCESS] Batch visualization saved to data/processed/dataloader_test.png")
    plt.close()

def main():
    args = parse_args()
    
    # 1. Instantiate the Dataset
    dataset = HubmapDataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        img_size=512
    )
    print(f"Dataset loaded with {len(dataset)} valid tiles.")

    # 2. Build the indices for the 3:5 Sampler
    d1_indices, d2_indices = build_sampler_indices(dataset, Path(args.meta_csv))
    print(f"Dataset 1 Tiles: {len(d1_indices)} | Dataset 2 Tiles: {len(d2_indices)}")

    sampler = RatioBatchSampler(
        d1_indices=d1_indices, 
        d2_indices=d2_indices, 
        d1_per_batch=3, 
        d2_per_batch=5
    )

    # 3. Create the DataLoader
    # Note: collate_fn must handle dictionaries and varying numbers of instances per image
    def custom_collate(batch):
        images = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        return images, targets

    dataloader = DataLoader(
        dataset, 
        batch_sampler=sampler, 
        collate_fn=custom_collate,
        num_workers=0
    )

    # 4. Fetch exactly one batch and visualize
    print("Fetching one 3:5 ratio batch...")
    for images, targets in dataloader:
        visualize_batch(images, targets)
        break # Only test one batch


if __name__ == "__main__":
    main()