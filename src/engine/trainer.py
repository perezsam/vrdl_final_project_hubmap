"""
HuBMAP 2026: Unified Training Engine
Handles dynamic Gradient Accumulation, EMA, Schedulers, and Corrupted Target Interception.
"""

import copy
import csv
from pathlib import Path
from typing import Tuple

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from torchmetrics.detection.mean_ap import MeanAveragePrecision


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model)
        self.ema.eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model: torch.nn.Module):
        with torch.no_grad():
            for ema_v, model_v in zip(self.ema.state_dict().values(), model.state_dict().values()):
                if ema_v.dtype.is_floating_point:
                    ema_v.copy_(self.decay * ema_v + (1.0 - self.decay) * model_v)


class HubmapTrainer:
    def __init__(
        self, model: torch.nn.Module, train_loader: DataLoader, val_loader: DataLoader,
        optimizer: torch.optim.Optimizer, device: torch.device, ema_decay: float = 0.999,
        accum_steps: int = 1, use_cosine: bool = False
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.ema = ModelEMA(self.model, decay=ema_decay)
        self.scaler = GradScaler('cuda')
        
        self.accum_steps = accum_steps
        self.use_cosine = use_cosine

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        epoch_loss = 0.0
        
        self.optimizer.zero_grad()
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            with autocast('cuda'):
                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                scaled_loss = losses / self.accum_steps

            self.scaler.scale(scaled_loss).backward()

            if (batch_idx + 1) % self.accum_steps == 0 or (batch_idx + 1) == len(self.train_loader):
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.ema.update(self.model)

            epoch_loss += losses.item()
            pbar.set_postfix(loss=f"{losses.item():.4f}")

        return epoch_loss / len(self.train_loader)

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> Tuple[float, float]:
        epoch_loss = 0.0
        metric = MeanAveragePrecision(iou_type="segm", iou_thresholds=[0.60], class_metrics=False, max_detection_thresholds=[10, 100, 500])
        metric.warn_on_many_detections = False
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} [Val]")
        for images, targets in pbar:
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

            with autocast('cuda'):
                self.ema.ema.train()
                loss_dict = self.ema.ema(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                epoch_loss += losses.item()

                self.ema.ema.eval()
                preds = self.ema.ema(images)

            for i in range(len(preds)):
                preds[i]["masks"] = (preds[i]["masks"].squeeze(1) > 0.5).to(torch.uint8)
                targets[i]["masks"] = targets[i]["masks"].to(torch.uint8)
                
                # --- INTERCEPTOR HOTFIX: Force strict length synchronization ---
                # Safely truncates corrupted human annotations where mask counts do not equal label counts
                m_len = len(targets[i]["masks"])
                l_len = len(targets[i]["labels"])
                b_len = len(targets[i]["boxes"]) if "boxes" in targets[i] else float('inf')
                
                min_len = min(m_len, l_len, b_len)
                
                targets[i]["masks"] = targets[i]["masks"][:min_len]
                targets[i]["labels"] = targets[i]["labels"][:min_len]
                if "boxes" in targets[i]:
                    targets[i]["boxes"] = targets[i]["boxes"][:min_len]

            preds_cpu = [{k: v.cpu() for k, v in p.items()} for p in preds]
            targets_cpu = [{k: v.cpu() for k, v in t.items()} for t in targets]
            
            metric.update(preds_cpu, targets_cpu)
            pbar.set_postfix(val_loss=f"{losses.item():.4f}")
            
        metric_results = metric.compute()
        map_60 = metric_results["map"].item()
        metric.reset()
        self.ema.ema.eval()
        
        return epoch_loss / len(self.val_loader), map_60

    def fit(self, epochs: int, save_dir: str):
        save_path = Path(save_dir)
        best_val_map = 0.0 
        
        scheduler = None
        if self.use_cosine:
            print("[INFO] Igniting Cosine Annealing LR Scheduler")
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
            
        interval_ckpts = []
        
        with open(save_path / "telemetry_log.csv", mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Epoch", "Train_Loss", "Val_Loss", "Val_mAP_60"])
        
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss, val_map = self.val_epoch(epoch)
            
            with open(save_path / "telemetry_log.csv", mode='a', newline='') as f:
                csv.writer(f).writerow([epoch, train_loss, val_loss, val_map])
            
            print(f"\n--- Epoch {epoch} Summary ---")
            print(f"Train Loss: {train_loss:.4f} | EMA Val Loss: {val_loss:.4f} | EMA Val mAP@0.60: {val_map:.4f}")
            if self.use_cosine: print(f"Learning Rate: {scheduler.get_last_lr()[-1]:.6e}")
            print()
            
            if val_map > best_val_map:
                best_val_map = val_map
                torch.save(self.ema.ema.state_dict(), save_path / "best_ema_model.pth")
                print(f"[SUCCESS] Best EMA Model saved! (Val mAP: {best_val_map:.4f})")
                
            if epoch % 5 == 0:
                ckpt_path = save_path / f"ema_model_epoch_{epoch}.pth"
                torch.save(self.ema.ema.state_dict(), ckpt_path)
                interval_ckpts.append(ckpt_path)
                if len(interval_ckpts) > 5:
                    oldest_ckpt = interval_ckpts.pop(0)
                    if oldest_ckpt.exists(): oldest_ckpt.unlink()

            if self.use_cosine:
                scheduler.step()