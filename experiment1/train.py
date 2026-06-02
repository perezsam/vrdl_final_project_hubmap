"""
HuBMAP YOLO26 Training Launcher.

Configured for mixed precision (AMP), hardware safety on RTX GPUs,
and fixed batch limits for safe concurrent dual-fold training.
"""

import argparse
import os
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments for the training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train YOLO26 Instance Segmentation on HuBMAP Vasculature."
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="The cross-validation fold to train (0, 1, 2, or 3).",
    )
    return parser.parse_args()


def main() -> None:
    """Initializes the model and executes the native training loop."""
    args = parse_args()

    # Define the configuration path corresponding to the target fold
    dataset_config = os.path.abspath(
        f"data/processed/yolo_dataset_fold_{args.fold}/hubmap_yolo.yaml"
    )

    if not os.path.exists(dataset_config):
        raise FileNotFoundError(
            f"Expected dataset config not found at: {dataset_config}. "
            f"Please run the data engine for fold {args.fold} first."
        )

    print(f"\n[INFO] Initializing SOTA YOLO26 Instance Segmentation Head...")
    # ABSOLUTE FIX: Point directly to the downloaded segmentation weights
    model = YOLO("./yolo26s-seg.pt")

    print(f"[INFO] Commencing Training Loop for Fold {args.fold}...")
    model.train(
        data=dataset_config,
        epochs=250,  # Compressed to 50 epochs to match stable baseline
        imgsz=512,  # Native dataset tile dimension
        # FIXED BOUNDARY: 24 safely allows 2 runs on a 24GB RTX A5000 (~11GB each)
        batch=24,  
        amp=True,  # Mandatory Automatic Mixed Precision for RTX hardware stability
        workers=2,  # Reduced CPU thread allocation to prevent dual-run bottleneck
        project="runs/yolo26_hubmap",
        name=f"fold_{args.fold}",
        # --- SURGICAL AUGMENTATIONS FOR PAS STAIN ---
        copy_paste=0.0,  # Explicitly disabled to avoid boundary seam artifacts
        mosaic=1.0,  # Enabled for cross-tile context optimization
        hsv_h=0.02,  # Tightened Hue jitter (PAS stain is highly color-specific)
        hsv_s=0.15,  # Moderated Saturation variation
        hsv_v=0.15,  # Moderated Brightness variation
        fliplr=0.5,  # Random horizontal flip
        flipud=0.5,  # Random vertical flip
        # --- HARDWARE-SAFE DENSITY CAPS ---
        max_det=1000,  # Replaces NMS caps to avoid out-of-memory overhead on dense tiles
    )


if __name__ == "__main__":
    main()