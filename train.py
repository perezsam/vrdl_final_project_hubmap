"""
HuBMAP 2026: Unified Modular Training Ignition Script
Supports dynamic resolutions, gradient accumulation, and optional advanced schedulers.
"""

import argparse
import csv
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader

from src.datasets.hubmap_dataset import HubmapDataset
from src.datasets.samplers import RatioBatchSampler
from src.models.mask_rcnn import build_swin_mask_rcnn
from src.utils.transforms import HubmapTransforms
from src.engine.trainer import HubmapTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train HuBMAP Swin-Mask R-CNN")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out_dir", type=str, default="work_dirs/unified_run")
    
    # --- MODULAR ENHANCEMENT FLAGS ---
    parser.add_argument("--img_size", type=int, default=512, help="Training resolution (e.g., 512, 1024, 1408)")
    parser.add_argument("--batch_size", type=int, default=2, help="Physical VRAM batch size limit per GPU")
    parser.add_argument("--accum_steps", type=int, default=1, help="Gradient accumulation steps for small batches")
    parser.add_argument("--protect_backbone", action="store_true", help="Applies 0.1x LR multiplier to Swin features")
    parser.add_argument("--use_cosine", action="store_true", help="Applies Cosine Annealing LR scheduler")
    
    return parser.parse_args()


def get_dataset_indices(dataset: HubmapDataset, meta_csv: Path, target_fold: int, is_train: bool):
    tile_to_ds = {}
    tile_to_split = {}
    with open(meta_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tile_to_ds[row["id"]] = int(row["dataset"])
            tile_to_split[row["id"]] = row[f"fold_{target_fold}"]

    d1_idx, d2_idx = [], []
    for idx, img_path in enumerate(dataset.image_paths):
        tile_id = img_path.stem
        ds_id = tile_to_ds.get(tile_id, -1)
        split = tile_to_split.get(tile_id, "train")
        target_split = "train" if is_train else "val"
        
        if split == target_split:
            if ds_id == 1: d1_idx.append(idx)
            elif ds_id == 2: d2_idx.append(idx)
                
    return d1_idx, d2_idx


def collate_fn(batch):
    return tuple(zip(*batch))


def main():
    args = parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Igniting Unified Training Engine on: {device} at {args.img_size}x{args.img_size}")

    ref_img_path = next((Path(args.data_dir) / "raw" / "train").glob("*.tif"))
    macenko_ref = cv2.cvtColor(cv2.imread(str(ref_img_path)), cv2.COLOR_BGR2RGB)

    train_dataset = HubmapDataset(
        images_dir=f"{args.data_dir}/raw/train",
        labels_dir=f"{args.data_dir}/processed/labels/train",
        transforms=HubmapTransforms(is_train=True, macenko_ref=macenko_ref, img_size=args.img_size)
    )
    
    val_dataset = HubmapDataset(
        images_dir=f"{args.data_dir}/raw/train",
        labels_dir=f"{args.data_dir}/processed/labels/train",
        transforms=HubmapTransforms(is_train=False, macenko_ref=macenko_ref, img_size=args.img_size)
    )

    folds_csv = Path(args.data_dir) / "processed" / "spatial_folds.csv"
    train_d1, train_d2 = get_dataset_indices(train_dataset, folds_csv, args.fold, is_train=True)
    val_d1, _ = get_dataset_indices(val_dataset, folds_csv, args.fold, is_train=False)

    # Calculate safe VRAM batching ratios
    d1_pb = max(1, args.batch_size // 2)
    d2_pb = args.batch_size - d1_pb
    if d2_pb == 0:
        d1_pb, d2_pb = 1, 0  # Fallback for batch_size=1

    train_sampler = RatioBatchSampler(train_d1, train_d2, d1_per_batch=d1_pb, d2_per_batch=d2_pb)
    train_loader = DataLoader(
        train_dataset, batch_sampler=train_sampler, collate_fn=collate_fn, 
        num_workers=4, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=1, sampler=torch.utils.data.SubsetRandomSampler(val_d1),
        collate_fn=collate_fn, num_workers=2, pin_memory=True
    )

    model = build_swin_mask_rcnn(num_classes=4, pretrained=True)
    
    if args.protect_backbone:
        print("[INFO] Applying Backbone Protection (0.1x LR)")
        backbone_params, head_params = [], []
        for name, param in model.named_parameters():
            if "backbone.features" in name: backbone_params.append(param)
            else: head_params.append(param)

        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': args.lr * 0.1},
            {'params': head_params, 'lr': args.lr}
        ], weight_decay=0.05)
    else:
        print("[INFO] Standard Optimizer Configuration")
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)

    trainer = HubmapTrainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        optimizer=optimizer, device=device, ema_decay=0.999,
        accum_steps=args.accum_steps, use_cosine=args.use_cosine
    )
    
    trainer.fit(epochs=args.epochs, save_dir=args.out_dir)


if __name__ == "__main__":
    main()