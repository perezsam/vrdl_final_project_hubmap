"""
HuBMAP 2026: Phase 2 Semantic Refinement Bridge (Pseudo-Labeling)
Executes the Three-Gate Protocol: YOLO Vessel Extraction -> UNet Spatial Prior -> Boolean Subtraction.
Generates leak-free, high-purity Dataset 3 labels.
"""

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torchstain
from tqdm import tqdm
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ==========================================
# 1. UNET ARCHITECTURE (Must match Phase 0)
# ==========================================
class ConvNeXtV2UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model('convnextv2_nano.fcmae_ft_in22k_in1k', features_only=True, pretrained=False)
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
# 2. PSEUDO-LABELING ENGINE
# ==========================================
def run_semantic_bridge(args):
    device = torch.device(f"cuda:{args.device}")
    
    # Paths
    # d3_img_dir = Path(args.data_root) / "hubmap" / "train" # Adjust if your D3 path differs
    d3_img_dir = Path(args.data_root) / "processed" / "unlabeled_d3" / "images"
    out_label_dir = Path(args.data_root) / "processed" / f"pseudo_labels_fold{args.fold}"
    out_label_dir.mkdir(parents=True, exist_ok=True)
    
    yolo_weights = f"runs/segment/hubmap_2026_runs/yolo_stage2_fold{args.fold}/weights/best.pt"
    unet_weights = f"runs/unet_phase0/fold_{args.fold}/best_unet.pt"
    
    logging.info(f"Loading System A (Fold {args.fold}) Models to GPU {args.device}...")
    
    # Init YOLO
    yolo_model = YOLO(yolo_weights, task="segment")
    
    # Init UNet
    unet_model = ConvNeXtV2UNet().to(device)
    unet_model.load_state_dict(torch.load(unet_weights, map_location=device, weights_only=True))
    unet_model.eval()
    
    # Init Macenko Normalizer for UNet
    ref_img = np.load(Path(args.data_root) / "processed" / "macenko_reference.npy")
    macenko = torchstain.normalizers.MacenkoNormalizer(backend='numpy')
    macenko.fit(ref_img)

    images = list(d3_img_dir.glob("*.tif"))
    logging.info(f"Commencing GPU Matrix Subtraction on {len(images)} Dataset 3 tiles...")

    total_yolo_proposals = 0
    total_surviving_vessels = 0

    with torch.no_grad():
        for img_path in tqdm(images, desc="Bridging D3"):
            img_bgr = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]

            # -----------------------------------------
            # GATE 1: YOLO Vessel Extraction
            # -----------------------------------------
            yolo_results = yolo_model(img_bgr, imgsz=1024, conf=args.conf_thresh, verbose=False)[0]
            
            # If YOLO found nothing, skip
            if yolo_results.masks is None:
                continue
                
            # YOLO masks as (N, H, W) PyTorch Tensor on GPU
            yolo_mask_tensor = yolo_results.masks.data.to(device) # Shape: (N, imgsz, imgsz)
            yolo_mask_tensor = torch.nn.functional.interpolate(
                yolo_mask_tensor.unsqueeze(1), size=(h, w), mode='nearest'
            ).squeeze(1) # Upscale back to native (N, H, W)
            
            yolo_polygons = yolo_results.masks.xyn # Normalized polygons for saving
            total_yolo_proposals += len(yolo_polygons)

            # -----------------------------------------
            # GATE 2: UNet Spatial Prior
            # -----------------------------------------
            try:
                norm_img, _, _ = macenko.normalize(I=img_rgb)
            except Exception:
                norm_img = img_rgb # Fallback
                
            img_tensor = torch.tensor(norm_img).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            
            unet_logits = unet_model(img_tensor)
            unet_probs = torch.sigmoid(unet_logits).squeeze(0).squeeze(0) # Shape: (H, W)
            unet_binary = (unet_probs > 0.5).float() # Threshold Glomerulus

            # -----------------------------------------
            # GATE 3: Pure PyTorch Boolean Subtraction
            # -----------------------------------------
            # Multiply (N, H, W) by (H, W) leveraging broadcasting
            overlap = yolo_mask_tensor * unet_binary
            
            overlap_area = overlap.sum(dim=(1, 2))
            vessel_area = yolo_mask_tensor.sum(dim=(1, 2))
            
            # Tolerance: If more than 5% of the vessel is inside a glomerulus, delete it
            overlap_ratio = overlap_area / (vessel_area + 1e-6)
            valid_mask_indices = torch.where(overlap_ratio < 0.05)[0].cpu().numpy()

            # -----------------------------------------
            # EXPORT SURVIVORS
            # -----------------------------------------
            surviving_polygons = [yolo_polygons[i] for i in valid_mask_indices]
            total_surviving_vessels += len(surviving_polygons)
            
            if surviving_polygons:
                out_txt = out_label_dir / f"{img_path.stem}.txt"
                with open(out_txt, "w") as f:
                    for poly in surviving_polygons:
                        # Format: class_id x1 y1 x2 y2 ...
                        poly_flat = " ".join([f"{x:.6f} {y:.6f}" for x, y in poly])
                        f.write(f"0 {poly_flat}\n")

    deletion_rate = 100 * (1 - (total_surviving_vessels / (total_yolo_proposals + 1e-6)))
    logging.info(f"Phase 2 Complete. {total_surviving_vessels} high-purity vessels secured.")
    logging.info(f"UNet mathematically destroyed {total_yolo_proposals - total_surviving_vessels} False Positives ({deletion_rate:.1f}% deletion rate).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--fold", type=int, default=0, help="Target System (0 or 1)")
    parser.add_argument("--device", type=str, default="2", help="Target CUDA device")
    parser.add_argument("--conf_thresh", type=float, default=0.45, help="YOLO minimum confidence")
    
    args = parser.parse_args()
    run_semantic_bridge(args)