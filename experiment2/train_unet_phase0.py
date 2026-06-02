"""
HuBMAP 2026: Phase 0 UNet Spatial Prior (Pure FP32 Edition)
Target: RTX A4000 (16GB VRAM) Optimization
AMP is completely disabled. Runs in pure 32-bit floating point for maximum mathematical stability.
"""

import argparse
import csv
import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Any

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchstain
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ==========================================
# 1. COMPOSITE BOUNDARY-AWARE LOSS (NATIVE FP32)
# ==========================================
class BoundaryAwareLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        max_pool = F.max_pool2d(target, kernel_size=3, stride=1, padding=1)
        boundary = max_pool - target

        weight_map = torch.ones_like(target)
        weight_map[boundary > 0] = 5.0

        bce_weighted = F.binary_cross_entropy_with_logits(logits, target, weight=weight_map)
        bce_boundary = F.binary_cross_entropy_with_logits(logits, boundary)

        pred_sig = torch.sigmoid(logits)
        intersection = (pred_sig * target).sum(dim=(2, 3))
        union = pred_sig.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice_loss = 1.0 - (2.0 * intersection / (union + 1e-5)).mean()

        return (0.4 * bce_weighted) + (0.4 * dice_loss) + (0.2 * bce_boundary)

# ==========================================
# 2. CONVNEXT-V2-NANO UNET ARCHITECTURE
# ==========================================
class ConvNeXtV2UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model(
            'convnextv2_nano.fcmae_ft_in22k_in1k', 
            features_only=True, 
            drop_path_rate=0.1, 
            pretrained=True
        )
        self.up1 = nn.ConvTranspose2d(640, 320, kernel_size=2, stride=2)
        self.conv1 = nn.Sequential(nn.Conv2d(640, 320, 3, padding=1), nn.BatchNorm2d(320), nn.GELU())
        
        self.up2 = nn.ConvTranspose2d(320, 160, kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(nn.Conv2d(320, 160, 3, padding=1), nn.BatchNorm2d(160), nn.GELU())
        
        self.up3 = nn.ConvTranspose2d(160, 80, kernel_size=2, stride=2)
        self.conv3 = nn.Sequential(nn.Conv2d(160, 80, 3, padding=1), nn.BatchNorm2d(80), nn.GELU())
        
        self.up4 = nn.ConvTranspose2d(80, 80, kernel_size=4, stride=4)
        self.final_conv = nn.Conv2d(80, 1, kernel_size=1)

    def forward(self, x):
        features = self.encoder(x)
        e1, e2, e3, e4 = features[0], features[1], features[2], features[3]

        d = self.up1(e4)
        d = torch.cat([d, e3], dim=1)
        d = self.conv1(d)

        d = self.up2(d)
        d = torch.cat([d, e2], dim=1)
        d = self.conv2(d)

        d = self.up3(d)
        d = torch.cat([d, e1], dim=1)
        d = self.conv3(d)

        d = self.up4(d)
        return self.final_conv(d)

# ==========================================
# 3. DYNAMIC DATASET (GLOMERULUS ONLY)
# ==========================================
class GlomerulusDataset(Dataset):
    def __init__(self, data_root: Path, fold: int, split: str, img_size: int = 512):
        self.img_size = img_size
        self.img_dir = data_root / "processed" / f"yolo_dataset_fold_{fold}" / split / "images"
        self.polygons_path = data_root / "hubmap" / "polygons.jsonl"
        
        self.images = [p.stem for p in self.img_dir.glob("*.tif")]
        
        logging.info(f"Parsing {split.upper()} Glomerulus polygons...")
        self.glom_map = {}
        with open(self.polygons_path, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                if data["id"] in self.images:
                    gloms = [a["coordinates"][0] for a in data["annotations"] if a["type"] == "glomerulus"]
                    self.glom_map[data["id"]] = gloms

        ref_img_path = data_root / "processed" / "macenko_reference.npy"
        ref_img = np.load(ref_img_path)
        self.macenko = torchstain.normalizers.MacenkoNormalizer(backend='numpy')
        self.macenko.fit(ref_img)

        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=0.3),
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05, p=0.3)
        ]) if split == 'train' else None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_id = self.images[idx]
        img_path = str(self.img_dir / f"{img_id}.tif")
        
        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for poly in self.glom_map.get(img_id, []):
            pts = np.array(poly, np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 1)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented['image'], augmented['mask']
            
        if self.transform is None or np.random.rand() < 0.80:
            try:
                norm, _, _ = self.macenko.normalize(I=image)
                image = norm
            except Exception:
                pass 

        img_tensor = torch.tensor(image).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.tensor(mask).unsqueeze(0).float() 

        return img_tensor, mask_tensor

# ==========================================
# 4. TRAINING LOOP & TELEMETRY ENGINE
# ==========================================
def train_unet(args):
    data_root = Path(args.data_root)
    
    train_ds = GlomerulusDataset(data_root, args.fold, 'train', args.imgsz)
    val_ds = GlomerulusDataset(data_root, args.fold, 'val', args.imgsz)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device(f"cuda:{args.device}")
    model = ConvNeXtV2UNet().to(device)
    criterion = BoundaryAwareLoss().to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_loss = float('inf')
    save_dir = Path("runs/unet_phase0") / f"fold_{args.fold}"
    save_dir.mkdir(parents=True, exist_ok=True)

    csv_path = save_dir / "unet_telemetry_log.csv"
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train_Loss", "Val_Loss"])
        
    history = {"train": [], "val": []}

    logging.info(f"Firing up ConvNeXt-V2-Nano UNet Phase 0 on GPU {args.device} in Pure FP32 Mode...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        
        for imgs, masks in pbar:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            
            # Pure FP32 Math
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            
            # Gradient clipping remains for extreme outliers
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
            
        scheduler.step()
        train_loss /= len(train_loader)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]"):
                imgs, masks = imgs.to(device), masks.to(device)
                
                # Pure FP32 Validation
                logits = model(imgs)
                batch_val_loss = criterion(logits, masks)
                val_loss += batch_val_loss.item()
                    
        val_loss /= len(val_loader)
        
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        
        with open(csv_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, train_loss, val_loss])

        plt.figure(figsize=(10, 6))
        plt.plot(range(1, epoch + 2), history["train"], label='Train Loss (Composite)', color='#1f77b4', linewidth=2)
        plt.plot(range(1, epoch + 2), history["val"], label='Val Loss (Composite)', color='#ff7f0e', linewidth=2)
        plt.title(f"ConvNeXt-V2-Nano UNet Convergence (Fold {args.fold})", weight='bold', pad=15)
        plt.xlabel("Training Epochs")
        plt.ylabel("Boundary-Aware Loss")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(save_dir / "convergence_plot.png", dpi=300)
        plt.close()

        logging.info(f"Epoch {epoch+1} Complete | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), save_dir / "best_unet.pt")
            logging.info(f"--> Saved new Best UNet Model to {save_dir}/best_unet.pt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", type=str, default="3")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=16) 
    parser.add_argument("--epochs", type=int, default=150)
    
    args = parser.parse_args()
    train_unet(args)