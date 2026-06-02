"""
HuBMAP YOLO26 Rapid Recovery Script.

Resumes training from the last saved epoch if an OOM crash occurs.
"""

import argparse
import os
from ultralytics import YOLO

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume YOLO26 Training after OOM.")
    parser.add_argument("--fold", type=int, required=True, help="Fold to resume (0-3).")
    parser.add_argument("--batch", type=int, default=16, help="Fallback safe batch size.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    
    # Point directly to the checkpoint where the crash happened
    ckpt_path = os.path.abspath(f"runs/segment/runs/yolo26_hubmap/fold_{args.fold}/weights/last.pt")
    
    if not os.path.exists(ckpt_path):
        print(f"[FATAL] No checkpoint found at {ckpt_path}. Cannot resume.")
        return

    print(f"\n[INFO] Recovering Fold {args.fold} from {ckpt_path}...")
    model = YOLO(ckpt_path)
    
    print(f"[INFO] Resuming training with safer batch size ({args.batch})...")
    # Calling train(resume=True) automatically inherits the previous hyperparams
    # but allows us to override the batch size to prevent a second OOM.
    model.train(resume=True, batch=args.batch)

if __name__ == "__main__":
    main()