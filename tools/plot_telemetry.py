"""
HuBMAP 2026: Telemetry Visualizer
Reads the strict CSV logs and generates high-resolution, report-ready 
learning curves for Loss and Average Precision.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Report-Ready Telemetry Plots")
    parser.add_argument("--log_dir", type=str, default="work_dirs/swin_run", help="Directory containing telemetry_log.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    log_dir = Path(args.log_dir)
    csv_path = log_dir / "telemetry_log.csv"
    
    if not csv_path.exists():
        print(f"[ERROR] Cannot find telemetry log at {csv_path}")
        return

    # Load telemetry data
    df = pd.read_csv(csv_path)
    
    if df.empty:
        print(f"[ERROR] Telemetry log is empty.")
        return

    print(f"Loaded telemetry for {len(df)} epochs. Generating academic plots...")

    # Set professional styling for the report
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # ---------------------------------------------------------
    # Subplot 1: Loss Convergence (Train vs. EMA Val)
    # ---------------------------------------------------------
    ax1 = axes[0]
    sns.lineplot(data=df, x="Epoch", y="Train_Loss", ax=ax1, label="Train Loss", linewidth=2.5, color="#1f77b4")
    sns.lineplot(data=df, x="Epoch", y="Val_Loss", ax=ax1, label="EMA Val Loss", linewidth=2.5, color="#ff7f0e")
    
    ax1.set_title("Loss Convergence", weight="bold", pad=15)
    ax1.set_xlabel("Training Epochs", weight="bold")
    ax1.set_ylabel("Loss (Cross Entropy + Box + Mask)", weight="bold")
    ax1.legend(frameon=True, shadow=True)
    
    # ---------------------------------------------------------
    # Subplot 2: Competition Metric (mAP@0.60)
    # ---------------------------------------------------------
    ax2 = axes[1]
    # Check if the new mAP column exists (in case you plot an older log)
    if "Val_mAP_60" in df.columns:
        sns.lineplot(data=df, x="Epoch", y="Val_mAP_60", ax=ax2, label="Val mAP@0.60", linewidth=2.5, color="#2ca02c")
        
        # Highlight the best mAP epoch
        best_idx = df["Val_mAP_60"].idxmax()
        best_epoch = df.loc[best_idx, "Epoch"]
        best_map = df.loc[best_idx, "Val_mAP_60"]
        
        ax2.scatter(best_epoch, best_map, color="red", s=100, zorder=5, label=f"Best Model (Epoch {int(best_epoch)})")
        ax2.annotate(f"{best_map:.4f}", 
                     (best_epoch, best_map), 
                     textcoords="offset points", 
                     xytext=(0, 10), 
                     ha='center', 
                     weight="bold",
                     color="darkred")
    
    ax2.set_title("Competition Metric Progression", weight="bold", pad=15)
    ax2.set_xlabel("Training Epochs", weight="bold")
    ax2.set_ylabel("Mean Average Precision (mAP@0.60)", weight="bold")
    ax2.set_ylim(-0.05, 1.05) # mAP is bounded [0, 1]
    ax2.legend(frameon=True, shadow=True, loc="lower right")
    
    # Finalize and Save
    plt.tight_layout()
    out_path = log_dir / "report_learning_curves.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"[SUCCESS] High-resolution plot saved to {out_path}")

if __name__ == "__main__":
    main()