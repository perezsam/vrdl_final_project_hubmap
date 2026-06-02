"""
HuBMAP 2026: Phase 3 Final Ensemble Run
Pure training loop. Assumes build_final_dataset.py has already been executed.
"""

import argparse
import logging
from pathlib import Path
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def train_model(args):
    yaml_path = Path(args.data_root) / "processed" / "final_dataset" / "hubmap_final.yaml"
    
    if not yaml_path.exists():
        logging.error(f"Cannot find {yaml_path}. Run build_final_dataset.py first.")
        return

    logging.info(f"Igniting YOLO Training on GPU {args.device}...")
    
    model = YOLO("yolo26s-seg.pt", task="segment")
    
    model.train(
        data=str(yaml_path.absolute()),
        project="hubmap_2026_runs",
        name=args.run_name,
        epochs=args.epochs, 
        patience=args.patience,
        device=args.device,
        imgsz=1024,
        batch=args.batch,
        optimizer="AdamW",
        lr0=1e-3, 
        lrf=1e-5,
        warmup_epochs=3, 
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=90.0,
        flipud=0.5,
        fliplr=0.5,
        scale=0.1, 
        mosaic=0.5, 
        mixup=0.0,  
        copy_paste=0.0,
        amp=True,
        workers=8
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--device", type=str, default="3", help="Target CUDA device")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--run_name", type=str, default="yolo_final_submission")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=40)
    
    args = parser.parse_args()
    train_model(args)