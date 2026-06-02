"""
HuBMAP 2026: Local TTA Validation Harness
Evaluates the Multi-Scale TTA Ensemble directly against the local validation 
fold to guarantee score improvements before Kaggle submission.
Supports dynamic resolutions and intercepts corrupted annotations.
"""

import argparse
import csv
from pathlib import Path

import torch
from torch.amp import autocast
from torch.utils.data import DataLoader
from torchvision.ops import nms
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from tqdm import tqdm

from src.datasets.hubmap_dataset import HubmapDataset
from src.models.mask_rcnn import build_swin_mask_rcnn
from src.utils.transforms import HubmapTransforms


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Local TTA mAP@0.60")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--img_size", type=int, default=512, help="Resolution for TTA evaluation (e.g., 512, 1024)")
    parser.add_argument("--weights", type=str, required=True, help="Path to best_ema_model.pth")
    return parser.parse_args()


def density_adaptive_nms(boxes, scores):
    """Dynamically shifts NMS thresholds based on 4x TTA prediction density."""
    num_preds = len(boxes)
    if num_preds > 600:    # 150 instances * 4 passes
        iou_thresh = 0.30  
    elif num_preds > 120:  # 30 instances * 4 passes
        iou_thresh = 0.40  
    else:
        iou_thresh = 0.50  
    return nms(boxes, scores, iou_thresh)


def get_val_indices(dataset, meta_csv: Path, target_fold: int):
    tile_to_split = {}
    with open(meta_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["dataset"]) == 1: # Strictly evaluate on Expert Dataset 1
                tile_to_split[row["id"]] = row[f"fold_{target_fold}"]

    val_idx = []
    for idx, img_path in enumerate(dataset.image_paths):
        if tile_to_split.get(img_path.stem, "train") == "val":
            val_idx.append(idx)
    return val_idx


def collate_fn(batch):
    return tuple(zip(*batch))


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Igniting Local TTA Evaluator on {device} at {args.img_size}x{args.img_size}...")

    # 1. Build Validation Dataset (Dynamically accepts img_size)
    val_dataset = HubmapDataset(
        images_dir=f"{args.data_dir}/raw/train",
        labels_dir=f"{args.data_dir}/processed/labels/train",
        transforms=HubmapTransforms(is_train=False, img_size=args.img_size)
    )

    folds_csv = Path(args.data_dir) / "processed" / "spatial_folds.csv"
    val_idx = get_val_indices(val_dataset, folds_csv, args.fold)

    # Batch size 1 is required for unbatched TTA flips
    val_loader = DataLoader(
        val_dataset, batch_size=1, 
        sampler=torch.utils.data.SubsetRandomSampler(val_idx),
        collate_fn=collate_fn, num_workers=2
    )

    # 2. Load Model
    model = build_swin_mask_rcnn(num_classes=4, pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()

    # 3. Setup Strict Competition Metric
    metric = MeanAveragePrecision(iou_type="segm", iou_thresholds=[0.60], class_metrics=False, max_detection_thresholds=[10, 100, 500])
    metric.warn_on_many_detections = False

    # 4. TTA Inference Loop
    for images, targets in tqdm(val_loader, desc=f"Evaluating TTA (Fold {args.fold})"):
        img = images[0].to(device) # Shape: [C, H, W]
        _, h, w = img.shape
        
        all_boxes, all_confs, all_masks = [], [], []

        with torch.no_grad():
            with autocast('cuda'):
                # PASS 1: Standard
                p1 = model([img])[0]
                valid = p1['labels'] == 1
                if valid.any():
                    all_boxes.append(p1['boxes'][valid])
                    all_confs.append(p1['scores'][valid])
                    all_masks.append(p1['masks'][valid])

                # PASS 2: Horizontal Flip (Dim -1 is Width)
                p2 = model([torch.flip(img, [-1])])[0]
                valid = p2['labels'] == 1
                if valid.any():
                    boxes = p2['boxes'][valid]
                    boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                    all_boxes.append(boxes)
                    all_confs.append(p2['scores'][valid])
                    all_masks.append(torch.flip(p2['masks'][valid], [-1]))

                # PASS 3: Vertical Flip (Dim -2 is Height)
                p3 = model([torch.flip(img, [-2])])[0]
                valid = p3['labels'] == 1
                if valid.any():
                    boxes = p3['boxes'][valid]
                    boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
                    all_boxes.append(boxes)
                    all_confs.append(p3['scores'][valid])
                    all_masks.append(torch.flip(p3['masks'][valid], [-2]))

                # PASS 4: Diagonal Flip (Dims -1 and -2)
                p4 = model([torch.flip(img, [-1, -2])])[0]
                valid = p4['labels'] == 1
                if valid.any():
                    boxes = p4['boxes'][valid]
                    boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
                    boxes[:, [1, 3]] = h - boxes[:, [3, 1]]
                    all_boxes.append(boxes)
                    all_confs.append(p4['scores'][valid])
                    all_masks.append(torch.flip(p4['masks'][valid], [-1, -2]))

        if not all_boxes:
            continue

        # 5. Ensemble & NMS
        cat_boxes = torch.cat(all_boxes)
        cat_confs = torch.cat(all_confs)
        cat_masks = torch.cat(all_masks).squeeze(1)

        keep_idx = density_adaptive_nms(cat_boxes, cat_confs)
        
        # 6. Format for Torchmetrics
        final_masks = (cat_masks[keep_idx] > 0.5).to(torch.uint8)
        final_confs = cat_confs[keep_idx]
        final_labels = torch.ones_like(final_confs, dtype=torch.int64) # Class 1 (blood_vessel)

        preds_cpu = [{"masks": final_masks.cpu(), "scores": final_confs.cpu(), "labels": final_labels.cpu()}]
        
        # Format Target
        target_masks = targets[0]["masks"].to(torch.uint8)
        target_labels = targets[0]["labels"]
        
        # --- INTERCEPTOR HOTFIX: Force strict length synchronization ---
        min_len = min(len(target_masks), len(target_labels))
        target_masks = target_masks[:min_len]
        target_labels = target_labels[:min_len]
        
        # Only evaluate against blood_vessel ground truth
        valid_tgt = target_labels == 1
        targets_cpu = [{"masks": target_masks[valid_tgt].cpu(), "labels": target_labels[valid_tgt].cpu()}]

        metric.update(preds_cpu, targets_cpu)

    print("\n==============================================")
    print("=== TTA ENSEMBLE VALIDATION COMPLETE ===")
    results = metric.compute()
    print(f"Local Ensembled mAP@0.60: {results['map'].item():.4f}")
    print("==============================================")


if __name__ == "__main__":
    main()