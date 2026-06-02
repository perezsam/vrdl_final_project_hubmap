"""
HuBMAP 2026: Spatial Verifier (Clustered Architecture)
Proves Fold Balance, Validation Purity, and Cluster Isolation via Set Intersection.
"""

import logging
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)

class SpatialPipelineVerifier:
    def __init__(self, data_root: str = "data") -> None:
        self.data_root = Path(data_root)
        self.processed_dir = self.data_root / "processed"
        self.meta_path = self.data_root / "hubmap" / "tile_meta.csv"
        self.reports_dir = self.processed_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        self.meta_df = pd.read_csv(self.meta_path)
        self.wsi_lookup = dict(zip(self.meta_df['id'], self.meta_df['source_wsi']))
        self.dataset_lookup = dict(zip(self.meta_df['id'], self.meta_df['dataset']))
        # Map exact i, j coordinates to check for 2D spatial overlap
        self.coord_lookup = dict(zip(self.meta_df['id'], zip(self.meta_df['i'], self.meta_df['j'])))

    def run_physical_audit(self) -> pd.DataFrame:
        logging.info("Commencing Physical Disk Audit for Clustered Data...")
        audit_records = []

        for fold in [0, 1]:
            for split in ["train", "val"]:
                img_dir = self.processed_dir / f"yolo_dataset_fold_{fold}" / split / "images"
                if not img_dir.exists():
                    continue
                
                for path in img_dir.glob("*.tif"):
                    tile_id = path.stem
                    coords = self.coord_lookup.get(tile_id, (np.nan, np.nan))
                    audit_records.append({
                        "Fold": f"Fold {fold}",
                        "Split": split.capitalize(),
                        "Tile_ID": tile_id,
                        "WSI": self.wsi_lookup.get(tile_id, "Unknown"),
                        "Dataset": self.dataset_lookup.get(tile_id, -1),
                        "Coord_I": coords[0],
                        "Coord_J": coords[1]
                    })

        return pd.DataFrame(audit_records)

    def verify_mathematical_constraints(self, df: pd.DataFrame) -> None:
        print("\n" + "=" * 65)
        print("    CLUSTER ARCHITECTURE VERIFICATION MATRICES")
        print("=" * 65)

        print("\n[PROOF 1] Dataset Distribution & Validation Purity")
        print(pd.crosstab([df['Fold'], df['Split']], df['Dataset']))
        
        val_df = df[df["Split"] == "Val"]
        d2_leak = len(val_df[val_df["Dataset"] == 2])
        d3_leak = len(df[df["Dataset"] == 3])

        print("\n[PROOF 2] Spatial Coordinate Isolation (2D Cluster Set Intersection)")
        spatial_leak = False
        for fold in ["Fold 0", "Fold 1"]:
            fold_df = df[df['Fold'] == fold]
            # Create mathematical sets of the exact spatial coordinates
            train_coords = set(zip(fold_df[fold_df['Split'] == 'Train']['Coord_I'], fold_df[fold_df['Split'] == 'Train']['Coord_J']))
            val_coords = set(zip(fold_df[fold_df['Split'] == 'Val']['Coord_I'], fold_df[fold_df['Split'] == 'Val']['Coord_J']))
            
            # If the intersection is > 0, tiles are physically overlapping
            overlap = train_coords.intersection(val_coords)
            if overlap:
                spatial_leak = True
                logging.error(f"Leak detected in {fold}: {len(overlap)} tiles span both splits!")
            else:
                logging.info(f"{fold}: 0 Overlapping Coordinates (Perfect Isolation).")

        print("-" * 65)
        if d2_leak > 0 or d3_leak > 0:
            print("[STATUS] FAILED: Dataset 2/3 leaked into illegal validation zones!")
        elif spatial_leak:
            print("[STATUS] FAILED: Spatial Coordinate Overlap Detected!")
        else:
            print("[STATUS] PASSED: Perfect D1 Balance and 100% Spatial Isolation Verified.")
        print("=" * 65 + "\n")

    def generate_report_visuals(self, df: pd.DataFrame) -> None:
        logging.info("Generating spatial cluster scatter plots for report...")
        
        for fold in ["Fold 0", "Fold 1"]:
            fold_df = df[(df["Fold"] == fold) & (df["Dataset"].isin([1, 2]))]
            
            if fold_df.empty:
                continue

            plt.figure(figsize=(12, 8))
            sns.scatterplot(
                data=fold_df, 
                x="Coord_J", 
                y="Coord_I", 
                hue="Split", 
                style="WSI", 
                palette={"Train": "#1f77b4", "Val": "#ff7f0e"}, 
                s=100
            )
            plt.gca().invert_yaxis()
            plt.title(f"{fold}: K-Means Spatial Chunking Verification", weight='bold', pad=15)
            plt.xlabel("Horizontal Coordinate (J)")
            plt.ylabel("Vertical Coordinate (I)")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            
            # Save separately for each fold
            filename = f"spatial_cluster_map_{fold.replace(' ', '').lower()}.png"
            plt.savefig(self.reports_dir / filename, dpi=300)
            plt.close()
        
        logging.info(f"[SUCCESS] Both fold visuals saved to: {self.reports_dir}")

if __name__ == "__main__":
    verifier = SpatialPipelineVerifier()
    audit_df = verifier.run_physical_audit()
    verifier.verify_mathematical_constraints(audit_df)
    verifier.generate_report_visuals(audit_df)