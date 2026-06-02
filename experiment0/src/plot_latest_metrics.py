import os
import json
import glob
import argparse
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(description='Plot training convergence metrics for a given fold')
    parser.add_argument('--work-dir', required=True, help='Path to the fold directory (e.g., runs/cascade_swin_s_fold0)')
    return parser.parse_args()

def get_latest_log(work_dir):
    """Finds the most recent MMEngine scalars.json log file."""
    search_path = os.path.join(work_dir, '*', 'vis_data', 'scalars.json')
    log_files = glob.glob(search_path)
    
    if not log_files:
        search_path = os.path.join(work_dir, '*.json')
        log_files = glob.glob(search_path)
        
    if not log_files:
        raise FileNotFoundError(f"Could not find any JSON log files in {work_dir}")
        
    newest_log = max(log_files, key=os.path.getmtime)
    return newest_log

def main():
    args = parse_args()
    work_dir = args.work_dir
    
    try:
        latest_log = get_latest_log(work_dir)
        print(f"[INFO] Parsing telemetry from: {latest_log}")
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return

    steps = []
    losses = []
    val_epochs_raw = []
    val_ap50 = []

    # Parse the JSON lines
    with open(latest_log, 'r') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if 'loss' in data:
                    steps.append(data['step'])
                    losses.append(data['loss'])
                if 'coco/segm_mAP_50' in data:
                    val_epochs_raw.append(data['step']) 
                    val_ap50.append(data['coco/segm_mAP_50'])
            except json.JSONDecodeError:
                continue

    if not steps or not val_ap50:
        print(f"[ERROR] Could not find complete training/val metrics in {latest_log} yet. (Still on Epoch 1?)")
        return

    # Dynamically align the Validation X-axis to the Training X-axis
    max_train_step = max(steps)
    max_val_epoch = max(val_epochs_raw)
    steps_per_epoch = max_train_step / max_val_epoch
    val_steps = [epoch * steps_per_epoch for epoch in val_epochs_raw]

    # Plotting
    fig, ax1 = plt.subplots(figsize=(10, 6), dpi=150)

    # Plot Training Loss (Red)
    color1 = 'tab:red'
    ax1.set_xlabel('Training Steps', fontweight='bold')
    ax1.set_ylabel('Total Loss', color=color1, fontweight='bold')
    ax1.plot(steps, losses, color=color1, alpha=0.6, label='Training Loss')
    ax1.tick_params(axis='y', labelcolor=color1)

    # Create dual Y-axis
    ax2 = ax1.twinx()  

    # Plot Validation AP50 (Blue)
    color2 = 'tab:blue'
    ax2.set_ylabel('Validation Mask AP50', color=color2, fontweight='bold')
    ax2.plot(val_steps, val_ap50, color=color2, marker='o', linewidth=2, label='Validation AP50')
    ax2.tick_params(axis='y', labelcolor=color2)

    # Dynamic Title based on the Fold folder name
    fold_name = os.path.basename(work_dir.rstrip('/'))
    plt.title(f'Swin-S Cascade - {fold_name.upper()} Convergence', fontsize=14, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    # FIX: Generate unique output name to prevent overwriting across folds
    output_filename = f"{fold_name}_convergence.png"
    fig.tight_layout()
    plt.savefig(output_filename)
    print(f"[SUCCESS] Telemetry curve saved cleanly to: {output_filename}")

if __name__ == '__main__':
    main()