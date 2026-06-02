import torch
import argparse
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True, help="Path to work_dirs/fold_X_run")
    parser.add_argument("--out", type=str, required=True, help="Output filename (e.g., swa_fold0.pth)")
    return parser.parse_args()

def main():
    args = parse_args()
    checkpoints = list(Path(args.dir).glob("ema_model_epoch_*.pth"))
    
    # Sort and take the last 3 epochs (e.g., 20, 25, 30)
    checkpoints = sorted(checkpoints, key=lambda x: int(x.stem.split('_')[-1]))[-3:]
    
    if not checkpoints:
        print("No interval checkpoints found!")
        return

    print(f"Averaging {len(checkpoints)} checkpoints: {[c.name for c in checkpoints]}")
    
    swa_state = None
    for ckpt in checkpoints:
        state = torch.load(ckpt, map_location="cpu")
        if swa_state is None:
            swa_state = {k: v.clone().float() for k, v in state.items()}
        else:
            for k, v in state.items():
                swa_state[k] += v.float()
                
    for k in swa_state.keys():
        swa_state[k] /= len(checkpoints)
        
    torch.save(swa_state, args.out)
    print(f"[SUCCESS] SWA weights saved to {args.out}")

if __name__ == "__main__":
    main()