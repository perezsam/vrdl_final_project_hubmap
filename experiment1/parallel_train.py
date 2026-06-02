"""
HuBMAP YOLO26 Parallel Training Launcher.

Deploys an additional cross-validation fold on the same GPU
using strict fixed-batch boundaries to maximize VRAM utilization.
"""

import argparse
import os
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments for the concurrent training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train a parallel YOLO26 fold on shared VRAM."
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=1,
        help="The cross-validation fold to train (typically 1, 2, or 3).",
    )
    return parser.parse_args()


def main() -> None:
    """Initializes the model and executes a fixed-memory training loop."""
    args = parse_args()

    # Locate the target fold configuration
    dataset_config = os.path.abspath(
        f"data/processed/yolo_dataset_fold_{args.fold}/hubmap_yolo.yaml"
    )

    if not os.path.exists(dataset_config):
        raise FileNotFoundError(
            f"Expected dataset config not found at: {dataset_config}. "
            f"Please verify your data engine output for fold {args.fold}."
        )

    print(f"\n[INFO] Initializing Parallel YOLO26 Architecture for Fold {args.fold}...")
    # Targets the identical SOTA base model architecture
    model = YOLO("yolo26s.pt", task="segment")

    print(f"[INFO] Commencing Fixed-Memory Parallel Run on Fold {args.fold}...")
    model.train(
        data=dataset_config,
        epochs=50,
        imgsz=512,
        # FIXED BOUNDARY: Forces a safe memory footprint alongside Fold 0
        batch=16,
        amp=True,
        workers=2,  # Reduced data loading threads to prevent CPU thrashing
        project="runs/yolo26_hubmap",
        name=f"fold_{args.fold}",
        # --- STAIN-SPECIFIC AUGMENTATIONS ---
        copy_paste=0.0,
        mosaic=1.0,
        hsv_h=0.02,
        hsv_s=0.15,
        hsv_v=0.15,
        fliplr=0.5,
        flipud=0.5,
        max_det=1000,
    )


if __name__ == "__main__":
    main()